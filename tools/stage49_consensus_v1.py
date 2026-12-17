"""Exploratory fallback to fixed TRAIN800 using only frozen routing decisions."""
from stage48_report_v1 import ROOT,check,load,read,sha,fmt,np,json,LENGTHS,B,Path
import argparse

SEED=490579
RULES={'unanimous':3,'majority':2}
KEYS=['policy','vs800','vs_original','matching','gain','loss','switch_rate']

def vote(c,v):
    counts=np.eye(8,dtype=int)[c].sum(1)
    a=np.where(counts.max(1)>=v,counts.argmax(1),1)
    for row,k in zip(c,a):
        direct=[i for i in set(row) if list(row).count(i)>=v]
        check(k==(direct[0] if direct else 1),'vote')
    return a

def historical(out):
    from stage47_bank_report_v1 import verify,TASKS,WIKI,metric_value,score_fields
    records,known,c,_,hashes=verify(out,'complete')
    summary=read(out/'complete_summary.json')
    check(hashes==summary['private_shard_sha256'],'bank')
    selected={name:vote(c,v) for name,v in RULES.items()}
    tasks={}
    for task in TASKS:
        ids=np.array([i for i,r in enumerate(records) if r['task']==task])
        rows=np.arange(len(ids))
        scores=np.array([[metric_value(dict(task=task,**score_fields(records[i],known[i][j])))
                          for j in range(8)] for i in ids])
        wiki=task==WIKI
        n=sum(sum(records[i]['target_lengths']) for i in ids) if wiki else len(ids)
        def aggregate(x):
            m=float(x.sum()/n)
            return float(np.exp(m)) if wiki else m
        base=scores[:,1]
        tasks[task]=dict(n=len(ids),fixed800=aggregate(base),
                         original=aggregate(scores[rows[:,None],c[ids]].mean(1)))
        for key,col in [('static800','fixed800'),('dynamic','original')]:
            check(np.isclose(tasks[task][col],summary['tasks'][task]['metrics'][key]['ppl' if wiki else 'value'],
                             atol=1e-10,rtol=0),'historic control')
        for name,choices in selected.items():
            a=choices[ids]
            chosen=scores[rows,a]
            item=dict(switches=int((a!=1).sum()),value=aggregate(chosen),
                      counts=np.bincount(a,minlength=8).tolist())
            if not wiki:
                item.update(rescued=int((chosen>base).sum()),lost=int((chosen<base).sum()),
                            corrected_if_either=int((scores[:,:2].max(1)>base).sum()),
                            corrected_if_any=int((scores.max(1)>base).sum()))
                check(item['rescued']-item['lost']==int(chosen.sum()-base.sum()),'MC')
            tasks[task][name]=item
    macro={k:float(np.mean([tasks[t][k]['value'] if k in RULES else tasks[t][k]
                            for t in TASKS if t!=WIKI])) for k in ['fixed800','original',*RULES]}
    return dict(tasks=tasks,macro=macro)

def summarize(stats):
    return {k:dict(estimate=float(x[0]),ci95=np.quantile(x[1:],[.025,.975]).tolist())
            for k,x in zip(KEYS,stats.T)}

def fresh(c,y,lengths):
    rng=np.random.default_rng(SEED)
    result={}
    for p in LENGTHS:
        mask=lengths==p
        cc=c[mask]
        n=len(cc)
        rows=np.arange(n)
        w=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=B)])/n
        for name,v in RULES.items():
            a=vote(cc,v)
            frequencies=w@np.eye(8)[a]
            for m,metric in enumerate(['kl','nll']):
                for part,s in [('first32',slice(0,1)),('later96',slice(1,4)),('all128',slice(0,4))]:
                    z=y[m,mask,s].mean(1)
                    pred=z[rows,a]
                    delta=z[:,1]-pred
                    original=z[rows[:,None],cc].mean(1)
                    stats=w@np.column_stack([pred,delta,original-pred,-pred,delta.clip(min=0),
                                             (-delta).clip(min=0),a!=1])
                    stats[:,3]+=(frequencies*(w@z)).sum(1)
                    check(np.max(np.abs(stats[:,1]-stats[:,4]+stats[:,5]))<1e-10,'balance')
                    result.setdefault(name,{}).setdefault(metric+'_'+part,[]).append(stats)
    return {k:{m:dict(pooled=summarize(np.mean(blocks,axis=0)),
                      lengths={str(p):summarize(b) for p,b in zip(LENGTHS,blocks)})
                for m,blocks in data.items()} for k,data in result.items()}

def report(r):
    tasks=r['historical']['tasks']
    table=r['fresh']
    primary=table['unanimous']['kl_all128']['pooled']
    msg='区间下界高于零，值得在其他语料复核。' if primary['vs800']['ci95'][0]>0 else '区间下界未高于零，尚不能据此主张胜过强静态。'
    lines=['# Stage49　路由器意见一致时再换层','',
           '沿用 OPT-13B 和同一组八个剪层方案，每次跳过 20 层。三份 Stage19 冻结模型在同一提示词上投票，默认选择固定 800。主规则要求三票一致才改路，补充观察至少两票一致。仅使用推理前可知的路由结果。','',
           f"三票一致规则在新 C4 上实际换路 {primary['switch_rate']['estimate']:.2%}，全 128 位置相对固定 800 的 KL 降幅为 {fmt(primary['vs800'])}。{msg}",'',
           '## 新 C4 文档','',
           '三种比较都用对照损失减投票方案损失，正值有利于投票方案。原动态为三个单路由器分别评分后的均值。组内打乱保持投票后各长度组的组合频率。','',
           '|规则|指标|损失|固定 800 减投票|原动态减投票|组内打乱减投票|',
           '|---|---|---:|---:|---:|---:|']
    for key,title in [('unanimous','三票'),('majority','两票')]:
        for metric,t in [('kl_first32','首 32 KL'),('kl_later96','后 96 KL'),('kl_all128','全 128 KL'),('nll_all128','全 128 NLL')]:
            d=table[key][metric]['pooled']
            lines.append(f"|{title}|{t}|{d['policy']['estimate']:.6f}|{fmt(d['vs800'])}|{fmt(d['vs_original'])}|{fmt(d['matching'])}|")
    for key,title in [('unanimous','三票'),('majority','两票')]:
        d=table[key]['kl_all128']['pooled']
        lines.append(f"\n{title}方案在 1,536 篇中换路 {round(d['switch_rate']['estimate']*1536)} 篇。按全部文档平均，换对时降低 KL {d['gain']['estimate']:.6f}，换错时增加 KL {d['loss']['estimate']:.6f}。")
    lines+=['','## 历史任务复核','',
            '选择题括号中给出相对固定 800 的纠错题数与新增错误题数。Wiki 使用平均每 token NLL 取指数。','',
            '|任务|固定 800|原动态|三票|两票|','|---|---:|---:|---:|---:|']
    for t,d in tasks.items():
        if t=='wikitext_conditional':
            lines.append(f"|Wiki 条件 PPL|{d['fixed800']:.3f}|{d['original']:.3f}|{d['unanimous']['value']:.3f}|{d['majority']['value']:.3f}|")
        else:
            cell=lambda x:f"{x['value']:.3%} (+{x['rescued']}/−{x['lost']})"
            lines.append(f"|{t}|{d['fixed800']:.3%}|{d['original']:.3%}|{cell(d['unanimous'])}|{cell(d['majority'])}|")
    lines+=['|选择题等权|'+'|'.join(f"{x:.3%}" for x in r['historical']['macro'].values())+'|','',
            '这项[探索方案](STAGE49_CONSENSUS_PROTOCOL_20261217.zh-CN.md)在采集期间、查看新得分前确定，历史任务已多次查看。新 C4 按四档长度分层抽文档，5,000 次配对重采样并重算频率，区间为 95% 分位区间。规则使用固定 800 的额外训练数据和三份模型的决策，未实测运行成本。','',
            '复用 Stage47 和 Stage48 的逐组合结果，程序为 tools/stage49_consensus_v1.py。[汇总数据](stage49_consensus_20261217.json)']
    return '\n'.join(lines)+'\n'

def main():
    p=argparse.ArgumentParser()
    p.add_argument('old',type=Path)
    p.add_argument('new',type=Path)
    args=p.parse_args()
    old=historical(args.old)
    c,y,l,_=load(args.new)
    data=fresh(c,y,l)
    original=read(ROOT/'analysis/stage48_frozen_c4_20261217.json')
    for v in data.values():
        for name,d in v.items():
            for key,ref in [('vs800','static800'),('vs_original','dynamic')]:
                check(abs(d['pooled'][key]['estimate']+d['pooled']['policy']['estimate']-
                          original['metrics'][name]['pooled'][ref]['estimate'])<1e-10,'Stage48 alignment')
    result=dict(stage=49,seed=SEED,repeats=B,historical=old,fresh=data,
                sources={str(f.relative_to(ROOT)):sha(f) for f in [Path(__file__).resolve(),
                   ROOT/'analysis/STAGE49_CONSENSUS_PROTOCOL_20261217.zh-CN.md',
                   ROOT/'tools/stage48_report_v1.py',ROOT/'tools/stage47_bank_report_v1.py',
                   args.old.resolve()/'complete_summary.json',args.new.resolve()/'done.json']})
    text=report(result)
    for path,content in [('stage49_consensus_20261217.json',json.dumps(result,allow_nan=False,indent=2)+'\n'),
                         ('STAGE49_CONSENSUS_20261217.zh-CN.md',text)]:
        with (ROOT/'analysis'/path).open('x') as stream:
            stream.write(content)
    print(text)

if __name__=='__main__':
    main()
