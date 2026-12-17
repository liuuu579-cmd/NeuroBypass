"""Aggregate Stage47 evidence from complete immutable shards, without fitting or selection."""
import argparse
from collections import Counter
import math
import numpy as np
from stage47_complete_bank_v1 import (OLD, SEEDS, DYN, STATIC, WIKI, TASKS, Path, read,
        matrix, work, partitions, require, sources, score_fields, metric_value, sha256, json, write)
from stage47_bank_stats_v1 import analyze

def verify(out, phase):
    cfg=read(out/'protocol.json')
    require(not cfg['probe'] and cfg['source_sha256']==sources(),'source drift')
    records,masks,known,choices=matrix()
    plan=work(records,known)
    require(sum(map(len,known))==cfg['reused_cells'],'cache drift')
    hashes={}
    for name in cfg['phases']:
        for rank in range(3):
            receipt=read(out/f'{name}_{rank}.json')
            f=out/f'private_{name}_{rank}.jsonl'
            hashes[f.name]=sha256(f)
            segment=plan[name][rank::3]
            require(receipt['sha256']==hashes[f.name] and len(segment)==receipt['count'],'shard')
            with f.open() as stream:
                for (index,route),line in zip(segment,stream,strict=True):
                    i,a,scores=json.loads(line)
                    require((i,a)==(index,route) and a not in known[i] and
                            len(scores)==len(records[i]['sequence_ids']) and math.isfinite(sum(scores)),
                            'score key, coverage or finiteness')
                    known[i][a]=scores
        if name==phase:
            break
    if phase=='complete':
        require(read(out/'done.json')['source_hashes_preserved'] and read(out/'status.json')['exit_code']==0,
                'incomplete job')
    indices=partitions(records) if phase=='pilot' else list(range(len(records)))
    n_routes=2 if phase=='fixed' else 8
    require(all(set(range(n_routes))<=known[i].keys() for i in indices),'coverage')
    require(sum(map(len,known))==cfg['reused_cells']+sum(cfg['new_cells'][k] for k in cfg['phases'][:cfg['phases'].index(phase)+1]),'cell count')
    return records,known,choices,indices,hashes

def accuracy_contrasts(y,c,rng):
    """Joint draws by question, retaining the three predictions for each question."""
    n=len(y)
    actual=y[np.arange(n)[:,None],c].mean(1)
    x=np.column_stack([actual,y,np.eye(8)[c].mean(1)])
    def estimates(s):
        base=[s[:,1],s[:,2],(s[:,1:9]*s[:,9:]).sum(1)]
        return 100*(s[:,:1]-np.stack(base,axis=1))
    observed=estimates(x.mean(0,keepdims=True))[0]
    boot=np.empty((5000,3))
    for start in range(0,len(boot),32):
        b=boot[start:start+32]
        sample=rng.integers(n,size=(len(b),n))+n*np.arange(len(b))[:,None]
        w=np.bincount(sample.ravel(),minlength=len(b)*n).reshape(len(b),n)
        b[:]=estimates((w@x)/n)
    return observed,boot

def result(out,phase):
    records,known,choices,indices,hashes=verify(out,phase)
    old={(r['task'],r['policy'],r['seed']):r for r in read(OLD/'summary.json')['quality'] if r['k']==20}
    rng=np.random.default_rng(470581)
    tasks={}
    observed=[]
    draws=[]
    for task in TASKS:
        ids=[i for i in indices if records[i]['task']==task]
        c=choices[ids]
        tokens=np.array([sum(records[i]['target_lengths']) for i in ids])
        wiki=task==WIKI
        groups=[records[i]['document'] if wiki else i for i in ids]
        def value(i,a):
            r=records[i]
            scores=known[i][a]
            primary=metric_value(dict(task=task,**score_fields(r,scores)))
            norm=r['normalization_lengths'] if task in ('hellaswag','piqa') else [1]*len(scores)
            check=-scores[0] if wiki else int(max(range(len(scores)),key=lambda j:scores[j]/norm[j])==r['gold'])
            require(check==primary,'score reconstruction')
            return primary
        dynamic=np.array([[value(i,a) for a in choices[i]] for i in ids])
        denominator=tokens.sum() if wiki else len(ids)
        fixed=np.array([[value(i,a) for a in [0,1]] for i in ids])
        if phase!='pilot':
            field='nll_per_token' if wiki else ('accuracy' if task=='winogrande' else 'accuracy_norm')
            for j,s in enumerate(SEEDS):
                require(abs(dynamic[:,j].sum()/denominator-old[task,DYN,s][field])<1e-9,'seed reproduction')
            require(abs(fixed[:,1].sum()/denominator-old[task,STATIC,None][field])<1e-9,'control reproduction')
        if phase=='fixed':
            tasks[task]={'records':len(ids),'dynamic':float(dynamic.mean(1).sum()/denominator),
                'static256':float(fixed[:,0].sum()/denominator),'static800':float(fixed[:,1].sum()/denominator),
                'metric':'nll_per_token' if wiki else 'accuracy'}
            continue
        y=np.array([[value(i,a) for a in range(8)] for i in ids],dtype=float)
        tasks[task]=analyze(task,y,c,groups,tokens)
        if not wiki:
            obs,boot=accuracy_contrasts(y,c,rng)
            observed.append(obs)
            draws.append(boot)
            for k,ref in enumerate(['static256','static800','shuffled']):
                require(abs(obs[k]-tasks[task]['comparisons'][ref]['delta'])<1e-8,'delta')
    macro={}
    if phase!='fixed':
        for k,ref in enumerate(['static256','static800','shuffled']):
            macro[ref]={'delta_pp':float(np.mean(observed,0)[k]),
                'ci95':np.quantile(np.mean(draws,0)[:,k],[.025,.975]).tolist()}
    return {'stage':47,'phase':phase,'records':len(indices),'tasks':tasks,'macro_mc':macro,
            'seeds':SEEDS,'private_shard_sha256':hashes,'protocol_sha256':sha256(out/'protocol.json'),
            'analysis_sha256':sha256(__file__),'macro_definition':'Equal task weight, paired bootstrap within task, 5000 replicates, RNG 470581. Positive favors dynamic.',
            'scope':'Existing Stage29 data, frozen models. No timing experiment.'}

def report(data):
    s=data['tasks']
    lines=['# Stage47　固定剪去 20 层时的逐题选层收益','',
        '沿用 OPT-13B、Stage19 的八个组合、三个冻结路由器及 Stage29 的全部历史评测输入。所有方法均执行 20 层。未重新训练或按任务挑选组合。','',
        '256 条训练文档选出的固定组合为索引 0。三份无输入检查点都选中第 0 轮，残差输出为零，索引 0 的预测代价严格最低，所以两者合并计分。路由器另使用 32 篇开发文档选择检查点。800 条训练文档选出的固定组合为索引 1。两者只在原始第 28、29 层的取舍不同，层编号从 0 开始。相同训练文档数不代表总搜索和训练成本相同。','',
        '打乱对照在每个任务内保留每个种子的选层频率，将路径随机分配给输入。表中使用精确期望。均匀随机对八个组合等概率抽取。Oracle 逐题查看正确性或未来 NLL 后挑选，仅供诊断。','',
        '|方法|HellaSwag ↑|PIQA ↑|WinoGrande ↑|三任务等权 ↑|Wiki 条件 PPL ↓|',
        '|---|---:|---:|---:|---:|---:|']
    for key,name in [('static256','固定 256 / 无输入'),('static800','固定 800'),('uniform','均匀随机'),
                     ('shuffled','任务内打乱'),('dynamic','动态'),('oracle','逐题 Oracle')]:
        vals=[s[t]['metrics'][key]['value']*100 for t in TASKS[:3]]
        ppl=s[WIKI]['metrics'][key]['ppl']
        lines.append(f'|{name}|'+''.join(f'{v:.3f}%|' for v in vals+[np.mean(vals)])+f'{ppl:.3f}|')
    lines+=['',f"HellaSwag、PIQA 使用长度归一化准确率。Wiki 用平均的每 token NLL 取指数，打乱对照也先求 NLL 期望。Stage29 先算各种子条件 PPL 再平均，动态按原口径为 {s[WIKI]['metrics']['dynamic']['mean_seed_ppl']:.4f}。",'',
        '主要比较为三个选择题任务等权平均的动态减打乱准确率。正值有利于动态。括号为固定三个种子、按任务分别配对重采样 5,000 次的 95% 区间，每次重算选层频率。选择题单位为百分点，Wiki 为对照减动态的每 token NLL，按文章聚类。','',
        '|任务|相对固定 256|相对固定 800|相对打乱|','|---|---:|---:|---:|']
    for task in TASKS+['macro']:
        cols=[]
        for key in ['static256','static800','shuffled']:
            item=data['macro_mc'][key] if task=='macro' else s[task]['comparisons'][key]
            d=item['delta_pp' if task=='macro' else 'delta']
            lo,hi=item['ci95']
            cols.append(f'{d:+.4f} ({lo:+.4f}, {hi:+.4f})')
        lines.append('|'+task+'|'+'|'.join(cols)+'|')
    m=data['macro_mc']
    d=m['shuffled']['delta_pp']
    a=m['static256']['delta_pp']
    lo,hi=m['shuffled']['ci95']
    signal='区间跨零，逐题选择收益尚不明确。' if lo<=0<=hi else (
        '区间高于零，支持这些题上的逐题匹配收益。' if lo>0 else '区间低于零，动态分配在这些题上弱于打乱。')
    lines+=['',f'相对固定 256 的等权差值为 {a:+.4f} 个百分点。其中打乱减固定 256 为 {a-d:+.4f}，动态减打乱为 {d:+.4f}。{signal}',
        '', '三组路由器独立计分后平均。任务内打乱同时重排三个种子的选择，保留种子间相关性。汇总文件另列逐种子分布和 9,999 次单侧置换检验。Wiki 单窗口置换仅作描述。附加的等长度文章置换只在窗口数相同的文章之间交换。区间和辅助检验未校正多重比较。','',
        '原始输入和部分逐组合分数已在 Stage29 使用。所有复用单元均核对输入、组合及评分，补算采用原 FP16 SDPA 单序列评分函数，三张卡先重放历史记录。仅评价历史开发数据上的质量，不能直接外推到新模型或独立测试集，也没有测量吞吐和峰值显存。','',
        '主程序为 tools/stage47_complete_bank_v1.py，统计程序为 tools/stage47_bank_stats_v1.py 和 tools/stage47_bank_report_v1.py。原始运行目录为 runs/stage47_bank_20261217_02_main。']
    return '\n'.join(lines)+'\n'

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    p.add_argument('phase',choices=['pilot','fixed','complete'])
    args=p.parse_args()
    data=result(args.run,args.phase)
    write(args.run/f'{args.phase}_summary.json',data)
    if args.phase=='complete':
        with (args.run/'STAGE47_BANK_RESULTS_20261217.zh-CN.md').open('x') as f:
            f.write(report(data))
    print(json.dumps({'phase':args.phase,'macro_mc':data['macro_mc'],
                      'tasks':{t:s.get('comparisons',s) for t,s in data['tasks'].items()}}))
