"""Stage51 complete search audit and paired comparisons, with separate seed reports."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from stage51_evo_v1 import (validate_trace,CFG,calibration,SEEDS,ROOT,OLD,INPUT,HIST,require,sha256,
                            np,Path,json,read,write,hashlib,sys)
from stage47_paired_fixed_v1 import outcome,verify,replay_evo,TASKS,WIKI
from stage50_ttft_v1 import EV,S48
from stage50_data_v1 import S47

NAMES={'trio':'三小路由器','evo266':'EvoPress 266 代','evo64':'同池 64 代','old64':'Stage29 旧 64 代',
       'fixed800':'固定 800','full':'完整模型','sleb_nll_opt':'SLEB 适配','shortgpt_bi_opt':'ShortGPT 适配',
       'shortened_ppl_opt':'Shortened 适配','shortened_ppl_plus':'Shortened PPL+ 适配'}
COMPS=[('trio','evo266'),('evo266','evo64'),('evo64','old64'),('trio','old64'),('fixed800','evo266'),('trio','fixed800')]
DRAWS=5000
SEED=510583
def summary(run,seed,rows):
    cfg=read(run/'protocol.json')
    search=read(run/'search.json')
    done=read(run/'done.json')
    require(read(run/'status.json')['exit_code']==0 and done['sources_preserved'] and
            done['search_sha256']==sha256(run/'search.json') and seed==cfg['seed']==search['seed'],'run')
    require(cfg['config']==CFG and cfg['train_hash']==hashlib.sha256(calibration().tobytes()).hexdigest(),'train')
    trace=run/'trace.jsonl'
    require(sha256(trace)==search['trace_sha256'],'trace hash')
    winners=validate_trace(list(map(json.loads,trace.open())),seed)
    require([winners[g] for g in [64,266]]==[search['skips64'],search['skips266']] and
            search['changes']==[g for g in range(2,267) if winners[g]!=winners[g-1]],'winners')
    f=run/'private_scores.jsonl'
    require(sha256(f)==done['quality']['sha256'] and done['quality']['replays']==4,'scores')
    values=np.empty((len(rows),2))
    for i,(r,line) in enumerate(zip(rows,f.open(),strict=True)):
        idx,*scores=json.loads(line)
        require(idx==i and len(scores)==2,'ordering')
        for j,v in enumerate(scores):
            require(len(v)==len(r['target_lengths']) and np.isfinite(v).all(),'shape')
            if r['gold'] is None:
                direct=-v[0]
            else:
                n=r['normalization_lengths'] if r['task']!='winogrande' else [1]*len(v)
                direct=int(max(range(len(v)),key=lambda a:v[a]/n[a])==r['gold'])
            require(direct==outcome(r,v),'metric')
            values[i,j]=direct
        if winners[64]==winners[266]:require(scores[0]==scores[1],'duplicate')
    return values,dict(search=search,run=str(run.relative_to(ROOT)),receipt=sha256(run/'done.json'),protocol=sha256(run/'protocol.json'))

def reference():
    records,known,_,_,hs=verify(S47,'complete')
    rec=read(EV/'evaluation.json')
    require(hs==read(S47/'complete_summary.json')['private_shard_sha256']
            and rec['decisions_sha256']==sha256(EV/'private_decisions.npz') and rec['orders'][1]=='trio','baseline')
    a=np.load(EV/'private_decisions.npz')['historical'][:,1]
    data={'old64':replay_evo(records)}
    for k,idx in [('trio',a),('fixed800',np.ones(len(records),int))]:
        data[k]=np.array([outcome(r,known[i][idx[i]]) for i,r in enumerate(records)])[:,None]
    pos={(r['task'],r['sample']):i for i,r in enumerate(records)}
    legacy={k:np.full((len(records),1),np.nan) for k in list(NAMES)[5:]}
    for r in map(json.loads,HIST.open()):
        k=r['policy']
        if k in legacy:
            i=pos[r['task'],r['sample']]
            require(r['k']==(0 if k=='full' else 20) and np.isnan(legacy[k][i,0]),'legacy key')
            legacy[k][i,0]=outcome(records[i],r['scores'])
    require(all(np.isfinite(x).all() for x in legacy.values()),'legacy coverage')
    data.update(legacy)
    return records,data

def stats(records,data):
    rng=np.random.default_rng(SEED)
    names=list(NAMES)
    groups={}
    details={}
    for task in TASKS:
        ids=[i for i,r in enumerate(records) if r['task']==task]
        wiki=task==WIKI
        vals=np.column_stack([data[k][ids].mean(1) for k in names])
        weights=np.array([sum(records[i]['target_lengths']) if wiki else 1 for i in ids])
        key=[records[i]['document'] if wiki else i for i in ids]
        _,inv=np.unique(key,return_inverse=True)
        n=len(set(key))
        arr=np.zeros((n,1+len(names)))
        np.add.at(arr,inv.reshape(-1),np.column_stack([weights,vals]))
        sums=[arr.sum(0)[None,:]]
        for _ in range(DRAWS//50):
            ix=rng.integers(0,n,(50,n))+np.arange(50)[:,None]*n
            samples=np.bincount(ix.ravel(),minlength=50*n).reshape(50,n)
            sums.append(samples@arr)
        a=np.vstack(sums)
        groups[task]=(1 if wiki else 100)*a[:,1:]/a[:,:1]
        details[task]={k:((1 if wiki else 100)*data[k][ids].sum(0)/weights.sum()) for k in names}
    groups['macro']=np.mean([groups[t] for t in TASKS if t!=WIKI],0)
    details['macro']={k:np.mean([details[t][k] for t in TASKS if t!=WIKI],0) for k in names}
    ans={}
    for t,g in groups.items():
        table={};diff={}
        for j,k in enumerate(names):
            require(abs(float(np.mean(details[t][k]))-g[0,j])<1e-8,'seed average')
            v=float(g[0,j])
            item=dict(estimate=v,per_seed=details[t][k].tolist(),ci95=np.quantile(g[1:,j],[.025,.975]).tolist())
            if t==WIKI:
                item.update(ppl=float(np.exp(v)),mean_seed_ppl=float(np.exp(details[t][k]).mean()),
                           individual_ppl=np.exp(details[t][k]).tolist())
            table[k]=item
        for u,v in COMPS:
            d=(g[:,names.index(u)]-g[:,names.index(v)])*(-1 if t==WIKI else 1)
            diff[u+'_vs_'+v]=dict(estimate=float(d[0]),ci95=np.quantile(d[1:],[.025,.975]).tolist())
        ans[t]=dict(values=table,differences=diff)
    hist=read(EV/'quality.json')['historical']
    for t,v in ans.items():
        src=hist['macro_accuracy_pp'] if t=='macro' else hist['tasks'][t]['metrics']
        for k in ('trio','fixed800'):
            require(abs(src[k]['value']-v['values'][k]['ppl' if t==WIKI else 'estimate'])<1e-8,'Stage50 check')
    return ans

def report(d):
    s=d['results']
    def fmt(x):
        lo,hi=x['ci95']
        return f"{x['estimate']:+.4f} [{lo:+.4f}, {hi:+.4f}]"
    main=s['macro']['differences']['trio_vs_evo266']
    a,b=main['ci95']
    decision=('区间高于零，在当前题目和固定搜索种子下支持三小模型领先。' if a>0 else
              '区间低于零，在当前题目和固定搜索种子下支持 EvoPress 领先。' if b<0 else
              '区间跨零，无法据此认定任一方稳定领先，也未设等效界。')
    rows=['# Stage51　OPT-13B 剪掉一半层时的 EvoPress 预算复核','',
        f"主比较为三小模型减去 EvoPress 266 代的三项选择题等权准确率，差值为 {fmt(main)} 个百分点。{decision}",'',
        '## 同题对照','',
        '|方案|HellaSwag ↑|PIQA ↑|WinoGrande ↑|等权 ↑|Wiki 条件 PPL ↓|',
        '|---|---:|---:|---:|---:|---:|']
    for k,name in NAMES.items():
        rows.append('|'+name+'|'+''.join(f"{s[t]['values'][k]['estimate']:.3f}%|" for t in TASKS[:3]+['macro'])+f"{s[WIKI]['values'][k]['ppl']:.3f}|")
    rows+=['','HellaSwag 与 PIQA 使用 acc_norm，WinoGrande 使用 acc，合计 13,147 道选择题。Wiki 使用 746 个条件窗口，先在每个种子内按 token 加权，再对 NLL 取种子平均后取指数。旧报告的先取指数再平均口径另存于汇总数据。','',
       '## 三个搜索种子','',
       '|种子|64 代校准 KL|266 代校准 KL|最后一次换组合的代数|64 代等权|266 代等权|266 代 Wiki PPL|',
       '|---|---:|---:|---:|---:|---:|---:|']
    for i,(seed,z) in enumerate(zip(SEEDS,d['runs'])):
        r=z['search']
        rows.append(f"|{seed}|{r['kl64']:.6f}|{r['kl266']:.6f}|{max(r['changes'],default=1)}|{s['macro']['values']['evo64']['per_seed'][i]:.3f}%|{s['macro']['values']['evo266']['per_seed'][i]:.3f}%|{s[WIKI]['values']['evo266']['individual_ppl'][i]:.3f}|")
    rows+=['','## 配对差异','',
       '正值表示左侧方案更好。选择题以百分点计，Wiki 以右侧减左侧的每 token NLL 计。','',
       '|项目|三小模型对 266 代|同池 266 代对 64 代|三小模型对旧 64 代|','|---|---:|---:|---:|']
    for t in TASKS+['macro']:
        rows.append('|'+t+'|'+'|'.join(fmt(s[t]['differences'][k]) for k in ['trio_vs_evo266','evo266_vs_evo64','trio_vs_old64'])+'|')
    rows+=['','沿用全提示词一次选层、请求内固定路径。三小模型使用固定 800 作为默认组合。固定 800 用来检查路径本身的质量。全部方法使用同一骨干，除原始模型均剪 20 层。离线训练与搜索成本不相同。',
       '', 'EvoPress 对齐启动脚本的代数公式、种群、候选数与 token 预算，用 Stage13 训练数据组成 131,072 token 校准池，按 2,048 个 token 切段，按段内全部移位预测位置计算 KL。OPT、SDPA、保护前两层和校准语料等差异仍在，结果只代表本项目适配。旧 64 代沿用历史 44,800 token、按文档校准。其与同池 64 代之间的差异无法单独归因为增加样本量。选取每个预算点的当代胜者，未按下游得分再选种子或轮次。',
       '', '核对三个种子全部候选、筛选与精英轨迹，逐题重算准确率，核对 Stage50 的固定和动态得分。选择题在任务内配对重抽，Wiki 按文章重抽，各 5,000 次。95% 区间以本批模型和搜索种子为条件。辅助比较未做多重比较校正，历史评测数据已反复查看，不能据此宣称独立终测或普遍领先。',
       '', '[实验方案](STAGE51_PROTOCOL_20261217.zh-CN.md) · [分项统计](stage51_evo_20261217.json) · [生成与显存](STAGE51_RUNTIME_20261217.zh-CN.md) · [搜索和评分](../tools/stage51_evo_v1.py) · [统计程序](../tools/stage51_evo_report_v1.py)']
    return '\n'.join(rows)+'\n'

def main():
    records,data=reference()
    runs=[];a=[]
    require(len(sys.argv)==4,'three seed directories')
    for seed,path in zip(SEEDS,sys.argv[1:]):
        z,info=summary(Path(path).resolve(),seed,records)
        a.append(z);runs.append(info)
    for i,k in enumerate(['evo64','evo266']):data[k]=np.stack([z[:,i] for z in a],1)
    d=dict(stage=51,runs=runs,results=stats(records,data),names=NAMES,bootstrap=DRAWS,seed=SEED,
           units='MC percent and percentage points. Wiki NLL, positive differences favor left method.',script=sha256(__file__))
    text=report(d)
    write(ROOT/'analysis/stage51_evo_20261217.json',d)
    with (ROOT/'analysis/STAGE51_EVO_20261217.zh-CN.md').open('x') as f:f.write(text)
    print(text)
if __name__=='__main__':main()
