"""Check runtime evidence and report matched, rate-of-totals throughput."""
from stage51_runtime_v1 import *
import sys
from pathlib import Path

LABEL={'full40':'完整 40 层','static20':'固定 20 层','trio40':'动态常驻 40 层','trio24':'动态常驻 24 层','trio20':'动态按需 20 层'}
G=2**30
def collect(out):
    base=read(out/'runtime.json')
    require(read(out/'status.json')['exit_code']==0 and base['passed'] and base['all_path_checks']==24
            and base['program_sha256']==sha256(ROOT/'tools/stage51_runtime_v1.py')
            and base['trace_sha256']==sha256(out/'private_runtime.jsonl') and base['generated']==COUNT,'runtime')
    rows=list(map(json.loads,(out/'private_runtime.jsonl').open()))
    require(len(rows)==base['rows']==320,'rows')
    warm,items=inputs()
    keep=[set(range(40))-set(r['skips']) for r in read(BANK)['routes']]
    store={};answers={};index=0
    for repeat,order in enumerate([MODES,MODES[::-1]]):
        for mode in order:
            last=1
            for i,ids,route in (items if repeat==0 else items[::-1]):
                r=rows[index];index+=1
                a=route if mode.startswith('trio') else 1 if mode=='static20' else -1
                require((r['sample'],r['method'],r['round'],r['prompt_length'],r['route'])==(i,mode,repeat,len(ids),a),'order')
                require(answers.setdefault((i,a),r['output_sha256'])==r['output_sha256'],'output')
                require(r['kv']==(40 if a==-1 else 20)*5120*4*(len(ids)+COUNT-1),'kv')
                n=len(keep[a]-keep[last]) if mode=='trio20' else 0
                require(n==r['loaded'] and r['transfer_bytes']==n*base['block_bytes'],'transfer')
                require(abs(r['first']+r['decode']-r['seconds'])<1e-8 and r['first']>0 and r['decode']>0,'timing')
                require(r['reserved']>=r['peak']>=base['block_bytes']*int(mode[-2:]),'peak')
                last=a
                store[mode,repeat,i]=r
    return store,items,base

def summarize(out):
    s,items,base=collect(out)
    rng=np.random.default_rng(510582)
    lens=np.array([len(ids) for _,ids,_ in items])
    take=np.concatenate([rng.choice(np.flatnonzero(lens==p),size=(5000,8)) for p in np.unique(lens)],1)
    methods={};times={}
    for k in MODES:
        rows=[s[k,r,i] for r in range(2) for i,_,_ in items]
        def get(field):return np.array([x[field] for x in rows])
        seconds=get('seconds').reshape(2,32).mean(0)
        draws=np.r_[seconds.mean(),seconds[take].mean(1)]
        times[k]=draws
        by_length={str(p):COUNT/float(seconds[lens==p].mean()) for p in np.unique(lens)}
        methods[k]=dict(per_round_s=get('seconds').reshape(2,32).sum(1).tolist(),
            seconds_32=float(seconds.sum()),tps=COUNT/draws[0],ci95_tps=np.quantile(COUNT/draws[1:],[.025,.975]).tolist(),
            decode_tps=(COUNT-1)/get('decode').mean(),first_ms=1000*get('first').mean(),
            peak_allocated_gib=float(get('peak').max()/G),peak_reserved_gib=float(get('reserved').max()/G),
            peak_kv_mib=float(get('kv').max()/2**20),requests_with_load=int((get('loaded')>0).sum()),
            bytes_per_request=float(get('transfer_bytes').mean()),by_length_tps=by_length)
    key='trio20'
    for m,name in [(True,'with_transfer'),(False,'without_transfer')]:
        rows=[s[key,r,i] for r in range(2) for i,_,_ in items if (s[key,r,i]['loaded']>0)==m]
        methods[key][name]=dict(n=len(rows),first_ms=1000*np.mean([x['first'] for x in rows]),
                    loaded_layers=sum(x['loaded'] for x in rows))
    comp={}
    for k in MODES[2:]:
        comp[k]={}
        for baseline in MODES:
            rate=times[baseline]/times[k]
            comp[k][baseline]=dict(speedup=float(rate[0]),ci95_speedup=np.quantile(rate[1:],[.025,.975]).tolist(),
                allocated_saving=1-methods[k]['peak_allocated_gib']/methods[baseline]['peak_allocated_gib'])
    return dict(stage=51,analysis_sha256=sha256(__file__),input_sha256=sha256(out/'runtime.json'),seed=510582,
        prompts=len(items),bootstrap=5000,methods=methods,comparisons=comp,all_digest_checks=True,
        switches_from_default=sum(a!=1 for _,_,a in items),cold=base['cold_selective_first_seconds'])
def report(d,out):
    a=d['methods'];comp=d['comparisons']
    lines=['# Stage51　小型三票路由的生成吞吐与峰值显存','',
           'OPT-13B 采用 FP16 和 SDPA，单张 RTX 6000 Ada，batch 1。除完整模型外，四种部署每次实际执行 20 层。动态三种部署都读取完整提示词并使用同一份 Stage50 三小模型检查点。','',
           '|部署|每轮 32 篇总秒数|端到端 token/s ↑|解码 token/s ↑|首 token 毫秒 ↓|分配峰值 GiB ↓|保留峰值 GiB|KV 峰值 MiB|',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,r in a.items():
        lines.append(f"|{LABEL[k]}|{r['seconds_32']:.3f}|{r['tps']:.3f}|{r['decode_tps']:.3f}|{r['first_ms']:.2f}|{r['peak_allocated_gib']:.3f}|{r['peak_reserved_gib']:.3f}|{r['peak_kv_mib']:.1f}|")
    lines+=['','## 配对对照','',
            '表中是动态部署与各基准的端到端吞吐比，高于 1 表示动态更快。括号为分层配对 95% 区间。显存节省以完整模型的分配峰值为基准。','',
            '|部署|相对完整模型|相对固定 20 层|显存节省|','|---|---:|---:|---:|']
    def ratio(x):
        l,h=x['ci95_speedup']
        return f"{x['speedup']:.4f} ({l:.4f}, {h:.4f})"
    for k,r in comp.items():
        lines.append(f"|{LABEL[k]}|{ratio(r['full40'])}|{ratio(r['static20'])}|{r['full40']['allocated_saving']:.2%}|")
    r=a['trio20']
    lines+=['','## 换层开销与测量边界','',
        f"八条路径的并集为 24 层。其余 16 层永远不执行。只常驻并集即可实现所有候选且不需要在请求间换入权重。32 篇中有 {d['switches_from_default']} 篇选择了默认路径以外的组合。三种动态部署每篇生成的 64 个 token 全部相同。",
        '',f"严格 20 层部署按需将 CPU 主权重复制到换出层腾出的 GPU 空间。预热后 64 次请求中 {r['requests_with_load']} 次有权重传入，共换入 {r['with_transfer']['loaded_layers']} 层，平均每次请求 {r['bytes_per_request']/2**20:.2f} MiB。有传入和无传入的平均首 token 分别为 {r['with_transfer']['first_ms']:.2f} 和 {r['without_transfer']['first_ms']:.2f} 毫秒，两组提示词不同。首次从空缓存加载 20 层并生成第一步的两次计时为 {d['cold'][0]:.3f} 和 {d['cold'][1]:.3f} 秒，另计于主表之外。",
        '', '计时从 GPU 已有输入 ID 开始，到生成完成同步为止，包含动态选层和必要的换入。预先加载的通用权重、固定部署的初始化、分词、排队、输出回传和哈希核对不计时。每篇新建 KV，生成长度固定，忽略 EOS。解码速率只计后 63 步。所有速率用输出总量除以相应总时间。分配和保留峰值来自 PyTorch CUDA 计数，不含 CPU 主权重、进程上下文及非 PyTorch 分配。',
        '', 'Stage48 历史输入按 64、128、256、512 四档各抽 8 篇。两轮反转方案顺序与输入顺序。先按篇平均两轮耗时，组内配对重抽 5,000 次。区间按此固定请求顺序下的观测耗时计算，不能代表任意请求流中的换路代价，亦不覆盖跨机器和并发波动。',
        '',f"八条路径在三种动态部署上各验证预填充及再解码一步的 logits 与参考逐值相等。逐次复核路由、生成摘要、传输及 KV 字节数。详见[方案](STAGE51_PROTOCOL_20261217.zh-CN.md)、[统计数据](../runs/{out.name}/summary.json)、[采集程序](../tools/stage51_runtime_v1.py)和[核对程序](../tools/stage51_runtime_report_v1.py)。"]
    return '\n'.join(lines)+'\n'
if __name__=='__main__':
    out=Path(sys.argv[1])
    d=summarize(out)
    text=report(d,out)
    write(out/'summary.json',d)
    with (ROOT/'analysis/STAGE51_RUNTIME_20261217.zh-CN.md').open('x') as f:f.write(text)
    print(text)
