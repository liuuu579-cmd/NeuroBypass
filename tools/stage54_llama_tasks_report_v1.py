"""Audit full K20 task replay, paired bootstrap across questions and C4 diagnostics."""
from stage54_llama_tasks_v1 import *
def ci(a):
    return dict(estimate=float(a[0]),ci95=np.quantile(a[1:],[.025,.975]).tolist())
def stats(x):
    a,b,c=x.T
    return dict(fixed800=ci(a),fixed256=ci(b),trio=ci(c),trio_minus_fixed800=ci(c-a),trio_minus_fixed256=ci(c-b))
def question_stats(out,fit):
    verify_run(out)
    records=list(map(json.loads,(PRE/'private_tasks.jsonl').open()))
    assert sha(PRE/'private_tasks.jsonl')==read(PRE/'inputs.json')['sha256']
    default=read(fit/'k20_selection.json')['fallback']
    answers={};checked=0
    world=read(out/'complete.json')['world']
    for rank in range(world):
        meta=read(out/f'mc_{rank}.json')
        assert meta['selection']==sha(fit/'k20_selection.json') and meta['default']==default
        assert meta['sha_inputs']==sha(PRE/'inputs.json')
        f=out/f'private_{rank}.jsonl'
        assert sha(f)==meta['sha256']
        checked+=meta['checked']
        for i,j,a,b,c in map(json.loads,f.open()):
            assert i%world==rank and i not in answers and 0<=j<8
            assert (j!=default or a==c) and (j!=0 or b==c)
            answers[i]=(j,a,b,c)
    assert checked==384 and len(answers)==len(records)
    report={};draws=[]
    rng=np.random.default_rng(540586)
    for task in (*mc.TASKS,mc.WIKI):
        ix=[i for i,r in enumerate(records) if r['task']==task]
        z=np.array([answers[i] for i in ix]);x=z[:,1:]
        assert np.isfinite(x).all()
        if task==mc.WIKI:
            den=sum(records[i]['target_lengths'][0] for i in ix)
            info=dict(tokens=den,ppl=dict(zip(['fixed800','fixed256','trio'],np.exp(x.sum(0)/den).tolist())))
        else:
            assert np.isin(x,[0,1]).all()
            patterns,cnt=np.unique(x,axis=0,return_counts=True)
            w=rng.multinomial(len(ix),cnt/len(ix),size=5000)
            y=np.vstack((x.mean(0),w@patterns/len(ix)))
            draws.append(y)
            info=stats(y)
            info.update(wins=int(sum(x[:,2]>x[:,0])),losses=int(sum(x[:,2]<x[:,0])))
        info.update(n=len(ix),routes=np.bincount(z[:,0].astype(int),minlength=8).tolist())
        report[task]=info
    report['macro']=stats(np.mean(draws,axis=0))
    return dict(results=report,checks=checked,selection=sha(fit/'k20_selection.json'),
                sources=sha(out/'sources.json'),seed=540586)
def c4(ev,fit):
    verify_run(ev)
    info={}
    for k in KS:
        rng=np.random.default_rng(540587)
        path=ev/f'private_k{k}_scores.jsonl'
        assert sha(path)==read(ev/f'k{k}_audit.json')['scores']
        rows=list(map(json.loads,path.open()))
        default=read(fit/f'k{k}_selection.json')['fallback']
        a=np.array([r['choices'][-1] for r in rows])
        z=np.array([r['values'] for r in rows])[:,:,0]
        y=z[np.arange(len(a)),a];gap=z[:,default]-y
        groups=[]
        for p in [64,128,256,512]:
            ix=np.array([r['p']==p for r in rows])
            b=np.column_stack((z[ix,default],z[ix,0],y[ix]))
            groups.append(np.vstack((b.mean(0),rng.multinomial(256,np.full(256,1/256),size=5000)@b/256)))
        info[k]=dict(kl=stats(np.mean(groups,axis=0)),wins=int((gap>0).sum()),losses=int((gap<0).sum()),
            route_kl=z.mean(0).tolist(),fallback=default,seed=540587)
    return info
if __name__=='__main__':
    out,fit,ev,target=map(Path,sys.argv[1:])
    verify_run(fit)
    rep=question_stats(out,fit)
    rep.update(c4=c4(ev,fit),bootstrap=5000,program=sha(__file__))
    write(target,rep)
    print(rep['results']['macro'],rep['results'][mc.WIKI])
