"""Stage52 offline replay. No rerouting. Count demand loads at capacities 20 to 24."""
from pathlib import Path
from itertools import combinations
from collections import Counter
import os,json,hashlib
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
EV=ROOT/'runs/stage50_eval_20261217_01'
TEACHER=ROOT/'runs/stage50_teacher_20261217_01'
BANK=ROOT/'runs/stage19_parallel_20261112_03_codebook/k20_b08_bank.json'
HIST=ROOT/'runs/stage29_literature_20261113_01_main/private_inputs.jsonl'
S48=ROOT/'runs/stage48_frozen_c4_20261217_01_main'
RT=ROOT/'runs/stage51_runtime_20261217_01'
SEED=520579
def read(f):return json.loads(f.read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def check(v):
    if not v:raise ValueError('evidence')
def make_state():
    proto=read(S48/'protocol.json')
    check(sha(BANK)==proto['bank_sha256'] and sha(HIST)==proto['source_sha256'][str(HIST)])
    check(sha(TEACHER/'distill.json')==read(EV/'evaluation.json')['hashes'][str((TEACHER/'distill.json').relative_to(ROOT))])
    freq=[sum(z) for z in zip(*read(TEACHER/'distill.json')['counts'].values())]
    check(sum(freq)==34816)
    paths=[set(range(40))-set(r['skips']) for r in read(BANK)['routes']]
    union=set.union(*paths)
    check(len(union)==24 and all(len(s)==20 for s in paths))
    # Frequency of needing a layer under the original teacher, no downstream scores.
    priority=sorted(union,key=lambda i:(-sum(f for f,s in zip(freq,paths) if i in s),i))
    return freq,paths,priority

def table(paths,order,cap):
    # Each state stores exactly cap layers and never prefetches at run time.
    states=list(map(frozenset,combinations(sorted(order),cap)))
    pos={s:i for i,s in enumerate(states)}
    def choose(pool,requested):
        return frozenset(requested|set([x for x in order if x in pool and x not in requested][:cap-20]))
    start=pos[choose(set(order),paths[1])]
    trans={start:None}
    todo=[start]
    while todo:
        i=todo.pop()
        s=states[i]
        trans[i]=[]
        for p in paths:
            t=choose(s,p)
            check(p<=t and t<=s|p and len(t)==cap and t-s==p-s)
            j=pos[t]
            trans[i].append((j,len(t-s)))
            if j not in trans:
                todo.append(j);trans[j]=None
    return trans,start,sorted(states[start])

def simulate(data,mach):
    flow,state,_=mach
    output=[]
    for a in data:
        state,k=flow[state][a]
        output.append(k)
    return output

def main():
    freq,paths,priority=make_state()
    runtime=read(RT/'runtime.json')
    check(sha(RT/'private_runtime.jsonl')==runtime['trace_sha256'] and read(RT/'status.json')['exit_code']==0)
    block=runtime['block_bytes']
    rows=list(map(json.loads,(RT/'private_runtime.jsonl').open()))
    hist=list(map(json.loads,HIST.open()))
    check(sha(EV/'private_decisions.npz')==read(EV/'evaluation.json')['decisions_sha256'])
    with np.load(EV/'private_decisions.npz',allow_pickle=False) as f:
        seqs={k:f[k][:,1].tolist() for k in ('historical','c4')}
    check(len(seqs['historical'])==len(hist)==13893 and len(seqs['c4'])==1536)
    for t in sorted(set(r['task'] for r in hist)):
        seqs[t]=[a for a,row in zip(seqs['historical'],hist) if row['task']==t]
    results={}
    for capacity in range(20,25):
        machine=table(paths,priority,capacity)
        if capacity==20:
            for repeat in range(2):
                sub=[r for r in rows if r['round']==repeat and r['method']=='trio20']
                check(len(sub)==32 and [r['loaded'] for r in sub]==simulate([r['route'] for r in sub],machine))
                check(all(seqs['c4'][r['sample']]==r['route'] for r in sub))
        out={}
        for source,seq in seqs.items():
            counts=simulate(seq,machine)
            if capacity==24:check(not sum(counts))
            if capacity==20:
                check(counts==[len(paths[y]-paths[x]) for x,y in zip([1]+seq,seq)])
            item=dict(n=len(seq),routes=sorted(Counter(seq).items()),load_histogram=sorted(Counter(counts).items()),
                      requests_with_load=sum(v>0 for v in counts),layers=sum(counts),
                      average_mib=block*sum(counts)/len(seq)/2**20,max_layers=max(counts))
            if source in ('historical','c4'):
                rng=np.random.default_rng(SEED)
                null=[simulate(rng.permutation(seq).tolist(),machine) for _ in range(100)]
                item['shuffled_mib_quantiles']=np.quantile([block*sum(x)/len(seq)/2**20 for x in null],[.05,.5,.95]).tolist()
            out[source]=item
        results[capacity]=dict(initial=machine[2],extra_gib=(capacity-20)*block/2**30,streams=out)
    info=dict(stage=52,program_sha256=sha(Path(__file__)),teacher_counts=freq,priority=priority,
              validated_requests=64,bytes_per_layer=block,seed=SEED,capacities=results,
              source_hashes={str(f.relative_to(ROOT)):sha(f) for f in [EV/'evaluation.json',RT/'runtime.json',TEACHER/'distill.json',BANK,S48/'protocol.json']})
    lines=['# Stage52　动态选层时多留几层权重能减少多少传输','',
           'Stage51 的 32 条速度样本只触发了索引 0 和 1。为检查这种抽样的影响，按原记录顺序回放全部 1,536 篇 C4 和 13,893 条历史选择题及 Wiki 窗口。每条都保持 Stage50 三小路由器选中的原路径。这里按参数字节数计算传输需求，未测新配置的速度或实际显存峰值。','',
           '## 仅在缺层时换入','',
           '用蒸馏阶段 34,816 条输入上原三票的选层次数估计各层使用频率。起点为固定 800 加上使用频率最高的额外层。每个请求只换入当前路径缺失的层。若还有空间，则从上一请求留下的其余层中保留频率最高的层。同频按原层号从小到大选。层编号从 0 开始。冷启动不计。CPU 始终保留主权重。','',
           '|常驻层数|相对 20 层增加的参数 GiB|C4 换入请求|C4 MiB/请求|旧评测换入请求|旧评测 MiB/请求|旧评测单次最多换入层数|',
           '|---:|---:|---:|---:|---:|---:|---:|']
    for cap,r in results.items():
        a=r['streams']['c4'];b=r['streams']['historical']
        lines.append(f"|{cap}|{r['extra_gib']:.3f}|{a['requests_with_load']} / 1536|{a['average_mib']:.2f}|{b['requests_with_load']} / 13893|{b['average_mib']:.2f}|{b['max_layers']}|")
    lines+=['','## 请求顺序的影响','',
            '每条输入流另做 100 次随机排列，保持出现过的路径和各自次数。下表给出平均每请求所需 MiB 的中位数及第 5、95 百分位数，用于描述顺序变化，不能解释为总体置信区间。','',
            '|常驻层数|C4|旧评测|','|---:|---:|---:|']
    for cap,r in results.items():
        cells=[]
        for source in ['c4','historical']:
            lo,mid,hi=r['streams'][source]['shuffled_mib_quantiles']
            cells.append(f'{mid:.2f} [{lo:.2f}, {hi:.2f}]')
        lines.append(f"|{cap}|"+'|'.join(cells)+'|')
    lines+=['', '严格 20 层逐请求缺层数与 Stage51 的 64 次实测传输记录完全一致。模拟中逐次检查全部请求层存在、容量不超限、没有提前加载额外层。24 层覆盖全部八个候选，只要路径库不变，无需在请求间传入权重。低于 24 层时，即使某组数据的传输为零，也不能对其他输入作零传输保证。', '',
        '本轮为观察到速度样本的路径分布后追加的探索。部署时需要考虑主机内存、传输带宽、请求顺序和首 token 的尾延迟。所有额外显存数字只计权重，不包含缓存、临时张量或分配器开销。','',
        '[完整统计和分任务数据](stage52_residency_20261217.json) · [分析程序](../tools/stage52_residency_v1.py) · [前一阶段实测](STAGE51_RUNTIME_20261217.zh-CN.md)']
    for filename,content in [('stage52_residency_20261217.json',json.dumps(info,indent=2,allow_nan=False)),
                             ('STAGE52_RESIDENCY_20261217.zh-CN.md','\n'.join(lines))]:
        with (ROOT/'analysis'/filename).open('x') as stream:stream.write(content+'\n')
    print('\n'.join(lines))
if __name__=='__main__':main()
