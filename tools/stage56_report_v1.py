"""Aggregate Stage56 replays. Call with decision run, OPT greedy run, Llama matrix run and a new output path."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import sys,json,math
from stage56_llama_matrix_v1 import PRE,EVAL,FIT,ROOT,read,write,sha,data,previous,Path
from stage47_complete_bank_v1 import HIST,OLD,INPUT,TASKS,WIKI
from stage47_bank_report_v1 import verify,metric_value,score_fields
from stage50_data_v1 import S47
from stage54_opt_scores_v1 import S53

def decisions(src,name,tag):
    h=read(src/f'{name}_{tag}.json')
    p=src/f'private_{name}_{tag}.npz'
    assert sha(p)==h['decisions'] and sha(INPUT if name=='opt' else PRE/'private_tasks.jsonl')==h['task_source']
    d=dict(np.load(p,allow_pickle=False))
    for k,a in d.items():
        assert len(a)==h['rows'] and np.bincount(a,minlength=9).tolist()==h['counts'][k]
        assert a.min()>=0 and a.max()<=(8 if k=='fallback_greedy' else 7)
    for j in [0,1 if name=='opt' else 3,8]:
        d[{0:'fixed256',8:'greedy'}.get(j,'fixed800')]=np.full(len(a),j)
    return d

def get_c4(name,base,dec):
    opt=name=='opt'
    if opt:
        s=S53/'private_scores.jsonl'
        assert sha(s)==read(S53/'done.json')['scores']
        rows=list(map(json.loads,s.open()))
        scores=np.stack([np.mean([r[m] for r in rows],1) for m in ['kl','nll']],-1)
        assert sha(base/'private_greedy.json')==read(base/'checks.json')['scores']
        assert read(base/'checks.json')['mask']==sorted(read(OLD/'protocol.json')['global_path'][:20])
        lengths=[r['prompt_length'] for r in rows]
        original=[r['compact'][1] for r in rows]
    else:
        s=EVAL/'private_k20_scores.jsonl'
        assert sha(s)==read(EVAL/'k20_audit.json')['scores']
        labels={r['sample']:r for r in map(json.loads,s.open())}
        rows=[labels[r['sample']] for r in data()['held']]
        lengths=[r['p'] for r in rows]
        original=[r['choices'][-1] for r in rows]
        scores=np.array([r['values'] for r in rows])
    assert np.array_equal(original,dec['original'])
    greedy=read(base/'private_greedy.json')
    assert len(rows)==len(greedy)==(4096 if opt else 1024)
    extra=np.array([greedy[str(r['sample'])] for r in rows])
    z=np.concatenate([scores,extra[:,None,:]],1)
    assert z.shape==(len(rows),9,2) and np.isfinite(z).all()
    return z,np.array(lengths)

def get_tasks(name,lm,dec):
    if name=='opt':
        records,known,_,_,hs=verify(S47,'complete')
        assert hs==read(S47/'complete_summary.json')['private_shard_sha256']
        g={}
        for row in map(json.loads,HIST.open()):
            if row['policy']=='static_joint_kl':
                assert row['skips']==sorted(read(OLD/'protocol.json')['global_path'][:20])
                g[row['task'],row['sample']]=metric_value(row)
        assert len(g)==len(records)
        scores=np.asarray([[metric_value(dict(task=r['task'],**score_fields(r,v[j]))) for j in range(8)]
                            +[g[r['task'],r['sample']]] for v,r in zip(known,records,strict=True)])
    else:
        records=list(map(json.loads,(PRE/'private_tasks.jsonl').open()))
        scores=np.full((len(records),9),np.nan)
        old=previous()
        world=read(lm/'complete.json')['world']
        for rank in range(world):
            path=lm/f'private_mc_{rank}.jsonl'
            info=read(lm/f'shard_{rank}.json')
            assert sha(path)==info['sha256'] and info['checks']>0 and info['bank']==sha(FIT/'k20_bank.json')
            for i,row in map(json.loads,path.open()):
                assert i%world==rank and np.isnan(scores[i]).all()
                scores[i]=row
                assert old[i]==(dec['original'][i],row[0],row[3])
    assert np.isfinite(scores).all()
    tasks=np.array([r['task'] for r in records])
    tokens=np.array([sum(r['target_lengths']) for r in records])
    assert np.isin(scores[tasks!=WIKI],[0,1]).all() and sum(tasks!=WIKI)==13147
    return scores,tasks,tokens

def compare(z,grp,actions,is_mc=False):
    # Direction of every difference below is positive for better routing.
    factor=100. if is_mc else -1.
    unit=abs(factor)
    n=len(z)
    keys=list(actions)
    a=np.column_stack(list(actions.values()))
    actual=z[np.arange(n)[:,None],a]
    parts=[np.flatnonzero(grp==j) for j in sorted(set(grp))]
    averages=lambda x:np.mean([x[p].mean(0) for p in parts],0)
    shuffled=np.mean([z[p].mean(0)@np.eye(9)[a[p]].mean(0).T for p in parts],0)
    score=averages(actual)
    res={key:dict(value=float(unit*s),shuffle=float(unit*q),matching=float(factor*(s-q)),
                  counts=np.bincount(act,minlength=9).tolist(),by_group={str(grp[p[0]]):float(unit*val[p].mean()) for p in parts})
          for key,s,q,act,val in zip(keys,score,shuffled,a.T,actual.T,strict=True)}
    rng=np.random.default_rng(560582)
    main=['original','soft','gain']
    b=a[:,[keys.index(k) for k in main]]
    perm=np.zeros((9999,len(main)))
    draws=np.zeros((5000,len(main),4))
    for p in parts:
        observed=actual[p][:,[keys.index(k) for k in main]]
        f=np.eye(9)[b[p]].reshape(len(p),-1)
        reference=actual[p][:,[keys.index(k) for k in ['original','fixed800','fixed256']]]
        raw=np.column_stack([observed,reference,z[p],f])
        for lo in range(0,len(draws),50):
            ix=rng.integers(len(p),size=(50,len(p)))
            w=np.bincount((ix+np.arange(50)[:,None]*len(p)).ravel(),minlength=len(p)*50).reshape(50,-1)/len(p)
            boot=w@raw
            rand=(boot[:,6:15,None]*boot[:,15:].reshape(50,len(main),9).transpose(0,2,1)).sum(1)
            control=np.concatenate([rand[:,:,None],np.broadcast_to(boot[:,None,3:6],(50,len(main),3))],2)
            draws[lo:lo+50]+=factor*(boot[:,:3,None]-control)/len(parts)
        for j in range(0,len(perm),50):
            order=np.array([rng.permutation(p) for _ in range(min(50,len(perm)-j))])
            perm[j:j+len(order)]+=factor*z[p[:,None],b[order]].mean(1)/len(parts)
    for j,k in enumerate(main):
        res[k]['p_shuffle']=(1+int((perm[:,j]>=factor*score[keys.index(k)]-1e-10).sum()))/10000
        res[k]['ci95_gain']={t:np.quantile(draws[:,j,q],[.025,.975]).tolist()
                                  for q,t in enumerate(['shuffle','original','fixed800','fixed256'])}
    return dict(n=n,uniform=float(unit*averages(z[:,:8].mean(1))),
             oracle=float(unit*averages((z[:,:8].max if is_mc else z[:,:8].min)(1))),methods=res)

def report(name,src,base,lm,dest):
    d=decisions(src,name,'c4')
    z,grp=get_c4(name,base,d)
    c=compare(z[:,:,0],grp,d)
    for k,v in d.items():
        c['methods'][k]['nll']=float(z[np.arange(len(z)),v,1].mean())
    print(name,'C4',[(k,round(c['methods'][k]['value'],6),round(c['methods'][k]['matching'],6)) for k in ('original','soft','gain')])
    write(dest/f'{name}_c4.json',c)
    if not (lm/'complete.json').exists() and name=='llama':return
    d=decisions(src,name,'tasks')
    z,groups,tokens=get_tasks(name,lm,d)
    u=groups!=WIKI
    m=compare(z[u],groups[u],{k:v[u] for k,v in d.items()},True)
    for k,v in d.items():
        m['methods'][k]['wiki_ppl']=math.exp(z[np.flatnonzero(~u),v[~u]].sum()/tokens[~u].sum())
    assert abs(m['methods']['original']['value']-(53.893 if name=='opt' else 54.336))<.00051
    print(name,'MC',[(k,round(m['methods'][k]['value'],4)) for k in ('original','soft','gain')])
    write(dest/f'{name}_tasks.json',m)

if __name__=='__main__':
    src,og,lm,dest=map(Path,sys.argv[1:])
    dest.mkdir(exist_ok=False)
    for run in (src,og):assert read(run/'status.json')['exit_code']==0
    for name,base in [('opt',og),('llama',lm)]:report(name,src,base,lm,dest)
    if (lm/'complete.json').exists() and (dest/'llama_tasks.json').exists():
        assert read(lm/'status.json')['exit_code']==0
        write(dest/'verified.json',dict(program=sha(__file__),sources={p.name:sha(p/'status.json') for p in [src,og,lm]},
            files={p.name:sha(p) for p in dest.glob('*.json')},llama_greedy=sha(lm/'private_greedy.json')))
