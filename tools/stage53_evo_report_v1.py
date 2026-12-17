"""Post hoc comparisons of Stage53 on unchanged whole-prompt documents."""
from stage53_evo_v1 import *
import sys
def summary(x):
    return dict(estimate=float(x[0]),ci95=np.quantile(x[1:],[.025,.975]).tolist())
def main():
    out=Path(sys.argv[1])
    receipt=read(out/'receipt.json')
    raw=out/'private_evo.jsonl'
    require(read(out/'status.json')['exit_code']==0 and receipt['passed'] and receipt['sha256']==sha256(raw)
            and receipt['stage53']==sha256(S53/'done.json') and receipt['checks']==32,'receipt')
    require(receipt['evidence']==[sha256(run/'search.json') for run in RUNS] and
            receipt['masks']==[read(run/'search.json')['skips'+str(g)] for g in [64,266] for run in RUNS],'search')
    labels=list(map(json.loads,(S53/'private_scores.jsonl').open()))
    evo=list(map(json.loads,raw.open()))
    require(len(labels)==len(evo)==4096 and all(r['sample']==q[0]==i for i,(r,q) in enumerate(zip(labels,evo))),'rows')
    x=np.array([q[1] for q in evo])
    require(x.shape==(4096,6,2) and np.isfinite(x).all() and x.min()>=0,'scores')
    rows=np.arange(len(x))
    p=np.array([r['prompt_length'] for r in labels])
    a=np.array([r['compact'][1] for r in labels])
    d=np.array([r['compact'][0] for r in labels])
    stats={}
    orig=read(ROOT/'analysis/stage53_results_20261217.json')
    for j,m in enumerate(['kl','nll']):
        z=np.array([r[m] for r in labels]).mean(1)
        scores={'trio':z[rows,a],'fixed800':z[:,1],'single':z[rows,d],
                'evo64':x[:,:3,j].mean(1),'evo266':x[:,3:,j].mean(1)}
        for k in ('trio','fixed800','single'):
            require(abs(scores[k].mean()-orig['metrics'][m]['average'][k]['estimate'])<1e-10,'prior')
        for g,shift in [(64,0),(266,3)]:
            for i,s in enumerate(SEEDS):scores[f'g{g}_s{s}']=x[:,i+shift,j]
        for k,r in [('trio','evo266'),('trio','evo64'),('evo266','evo64'),('fixed800','evo266'),('single','evo266')]:
            scores[k+'_over_'+r]=scores[r]-scores[k]
        rng=np.random.default_rng(530582)
        draws=[]
        for length in LENGTHS:
            mat=np.column_stack(list(scores.values()))[p==length]
            require(len(mat)==1024,'sizes')
            weights=np.vstack([np.ones(1024),rng.multinomial(1024,np.full(1024,1/1024),size=5000)])/1024
            draws.append(weights@mat)
        combined=np.mean(draws,axis=0)
        stats[m]={name:summary(v) for name,v in zip(scores,combined.T)}
    report=['# Stage53 补充　相同续写窗口下的 EvoPress 对照','',
        '在完成 Stage53 主检验后追加本项比较。使用相同的 4,096 篇新 C4 文档。全部候选都执行 20/40 层，同一提示词的 128 个目标位置始终使用同一组合。选择每个 EvoPress 种子在第 64 和 266 代的胜者，不用任务得分或本批文档重新排序。','',
        '|方案|KL ↓|NLL ↓|','|---|---:|---:|']
    for k,title in [('trio','三小模型'),('single','单模型'),('fixed800','固定 800'),('evo64','同池 64 代平均'),('evo266','266 代平均')]+[(f'g{g}_s{s}',f'{g} 代种子 {s}') for g in [64,266] for s in SEEDS]:
        report.append(f"|{title}|{stats['kl'][k]['estimate']:.6f}|{stats['nll'][k]['estimate']:.6f}|")
    report+=['','两列均为右侧损失减去左侧损失，正值有利于左侧。','',
        '|比较|KL 差及 95% 区间|NLL 差及 95% 区间|','|---|---:|---:|']
    def fmt(v):return f"{v['estimate']:+.6f} [{v['ci95'][0]:+.6f}, {v['ci95'][1]:+.6f}]"
    for k,title in [('trio_over_evo266','三小模型对 266 代'),('trio_over_evo64','三小模型对 64 代'),
                     ('evo266_over_evo64','266 代对 64 代'),('fixed800_over_evo266','固定 800 对 266 代'),
                     ('single_over_evo266','单模型对 266 代')]:
        report.append(f"|{title}|{fmt(stats['kl'][k])}|{fmt(stats['nll'][k])}|")
    report+=['','所有指标均为逐 token 自然对数单位。KL 以完整模型为参照，NLL 使用真实后续文本。先对每篇文档平均三个独立搜索种子的指标，再按长度组内文档配对重抽 5,000 次，区间以本批模型为条件。32 个历史评分单元复算误差不超过 0.000001。','',
        '本表属于看到原续写数据结果后的探索。训练、搜索、校准量和选层目标有差异。EvoPress 对齐官方数值预算，使用本项目的 OPT 整层适配。强静态也在同一批输入上评分，应将组合搜索本身的效果与匹配收益分开讨论。','',
        '[主检验](STAGE53_RESULTS_20261217.zh-CN.md) · [搜索方案](STAGE51_PROTOCOL_20261217.zh-CN.md) · [统计数据](stage53_evo_20261217.json) · [采集程序](../tools/stage53_evo_v1.py) · [分析程序](../tools/stage53_evo_report_v1.py)']
    write(ROOT/'analysis/stage53_evo_20261217.json',dict(results=stats,seed=530582,draws=5000,
         evidence=sha256(out/'receipt.json'),script=sha256(__file__)))
    with (ROOT/'analysis/STAGE53_EVO_20261217.zh-CN.md').open('x') as f:f.write('\n'.join(report)+'\n')
    print('\n'.join(report))
if __name__=='__main__':main()
