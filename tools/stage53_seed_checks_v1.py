"""Supplemental descriptive contrasts for the three search restarts and task-wise shuffling."""
from stage51_evo_report_v1 import ROOT,verify,S47,EV,outcome,read,require,TASKS,WIKI,sha256,write,json,np,SEEDS
from stage53_evo_v1 import S53,RUNS
from pathlib import Path
D=ROOT/'analysis'
EXTRA=ROOT/'runs/stage53_evo_20261217_01'
rng=np.random.default_rng(530583)
def ci(x):
    return dict(value=float(x[0]),ci95=np.quantile(x[1:],[.025,.975]).tolist())

def main():
    records,known,_,_,_=verify(S47,'complete')
    a=np.load(EV/'private_decisions.npz')['historical'][:,1]
    scores=[]
    stage51=read(D/'stage51_evo_20261217.json')
    for k,run in enumerate(RUNS):
        f=run/'private_scores.jsonl'
        require(sha256(f)==read(run/'done.json')['quality']['sha256'],'hash')
        arr=[]
        for i,(row,line) in enumerate(zip(records,f.open(),strict=True)):
            idx,_,v=json.loads(line)
            require(i==idx,'order')
            arr.append(outcome(row,v))
        scores.append(arr)
    all_tasks={};mc=[]
    for t in TASKS:
        wiki=t==WIKI
        ix=np.array([i for i,r in enumerate(records) if r['task']==t])
        m=np.array([[outcome(records[i],known[i][j]) for j in range(8)] for i in ix])
        n=len(ix)
        weights=np.array([sum(records[i]['target_lengths']) if wiki else 1 for i in ix])
        groups=np.unique([records[i]['document'] if wiki else i for i in ix],return_inverse=True)[1].ravel()
        data=np.column_stack([weights,m[np.arange(n),a[ix]],np.asarray(scores).T[ix],m,np.eye(8)[a[ix]]])
        size=int(groups.max())+1
        sums=np.zeros((size,data.shape[1]))
        np.add.at(sums,groups,data)
        tmp=[sums.sum(0)[None,:]]
        for _ in range(100):
            sample=rng.integers(size,size=(50,size))+size*np.arange(50)[:,None]
            tmp.append(np.bincount(sample.ravel(),minlength=50*size).reshape(50,size)@sums)
        x=np.vstack(tmp)
        shuffled=(x[:,5:13]*x[:,13:]).sum(1)/x[:,13:].sum(1)
        actual=x[:,1:5]/x[:,0,None]
        ref=stage51['results'][t]['values']
        require(np.allclose(actual[0]*(1 if wiki else 100),[ref['trio']['estimate'],*ref['evo266']['per_seed']],atol=1e-10,rtol=0),'Stage51')
        ds=(np.column_stack([x[:,2:5],shuffled])-x[:,1,None])/x[:,0,None]*(1 if wiki else -100)
        if not wiki:mc.append(ds)
        all_tasks[t]=ds
    all_tasks['macro']=np.mean(mc,axis=0)
    tasks={t:{str(k):ci(x) for k,x in zip([*SEEDS,'shuffle'],v.T)} for t,v in all_tasks.items()}
    require(sha256(EXTRA/'private_evo.jsonl')==read(EXTRA/'receipt.json')['sha256'],'evo labels')
    labels=list(map(json.loads,(S53/'private_scores.jsonl').open()))
    z=np.array([x[1][3:] for x in map(json.loads,(EXTRA/'private_evo.jsonl').open())])
    comp=np.array([[np.mean(np.array(r[key])[:,r['compact'][1]]) for key in ['kl','nll']] for r in labels])
    diff=(z-comp[:,None,:]).reshape(4096,-1)
    c4=read(D/'stage53_evo_20261217.json')
    ds=np.zeros((5001,6))
    for length in [64,128,256,512]:
        subset=diff[[r['prompt_length']==length for r in labels]]
        ds+=np.vstack([np.ones(1024),rng.multinomial(1024,np.full(1024,1/1024),size=5000)])@subset/4096
    for j,key in enumerate(['kl','nll']):
        require(abs(ds[0,j::2].mean()-c4['results'][key]['trio_over_evo266']['estimate'])<1e-10,'Stage53')
        tasks['c4_'+key]={str(s):ci(x) for s,x in zip(SEEDS,ds[:,j::2].T)}
    selected=SEEDS[int(np.argmin([read(f/'search.json')['kl266'] for f in RUNS]))]
    res=dict(contrasts=tasks,bootstrap_seed=530583,paired_draws=5000,calibration_choice=selected,script=sha256(__file__),
             direction='Positive favors trio. MC in pp, Wiki and C4 in nats. Shuffle is marginal route expectation within task, recomputed at every bootstrap draw. Wiki clusters by article.')
    print(json.dumps(res,indent=2))
    write(D/'stage53_seed_checks_20261217.json',res)
if __name__=='__main__':main()
