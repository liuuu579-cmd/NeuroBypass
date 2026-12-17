"""Paired replay under the K20 complete matrix, conditional on fitted policies."""
from stage48_report_v1 import load,sha,read,check,ROOT,np,LENGTHS,json,Path
from stage49_consensus_v1 import vote
from stage47_bank_report_v1 import verify,TASKS,WIKI,metric_value,score_fields
from stage50_data_v1 import S47,S48,write
import sys

KEY=['teacher','single','trio','fixed800']
B=5000
rng=np.random.default_rng(500581)
def table(c,a):
    t=vote(c,3)
    return np.column_stack([t,a,np.ones(len(c),dtype=int)])
def fidelity(d):
    teacher=d[:,0]
    stats={}
    for name,x in zip(KEY,d.T):
        tp=int(((x==teacher)&(x!=1)).sum())
        stats[name]=dict(n=len(x),agreement=float((x==teacher).mean()),switches=int((x!=1).sum()),
            exact_switched=tp,switch_f1=float(2*tp/max(1,(x!=1).sum()+(teacher!=1).sum())),
            route_counts=np.bincount(x,minlength=8).tolist())
    return stats

def summarize(z):
    return {k:dict(value=float(v[0]),delta_teacher=float(v[0]-z[0,0]),
                   ci95_delta=np.quantile(v[1:]-z[1:,0],[.025,.975]).tolist()) for k,v in zip(KEY,z.T)}
def c4(a):
    c,y,l,_=load(S48)
    d=table(c,a)
    res=dict(fidelity=fidelity(d),metrics={})
    for m,name in enumerate(['kl','nll']):
        for tag,s in [('first32',slice(1)),('all128',slice(None))]:
            scores=y[m,:,s].mean(1)
            grouped=[];shuffled=[]
            for p in LENGTHS:
                mask=l==p
                n=int(mask.sum())
                idx=d[mask];z=scores[mask]
                w=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=B)])/n
                actual=w@z[np.arange(n)[:,None],idx]
                freq=(w@np.eye(8)[idx].reshape(n,-1)).reshape(B+1,len(KEY),8)
                matched=((w@z)[:,None,:]*freq).sum(2)-actual
                grouped.append(actual);shuffled.append(matched)
            est=np.mean(grouped,axis=0)
            avg=np.mean(shuffled,axis=0)
            data=summarize(est)
            for k,vals in zip(KEY,avg.T):
                data[k].update(matching=float(vals[0]),ci95_matching=np.quantile(vals[1:],[.025,.975]).tolist())
            res['metrics'][name+'_'+tag]=data
    return res
def historical(a):
    records,known,c,_,hs=verify(S47,'complete')
    check(hs==read(S47/'complete_summary.json')['private_shard_sha256'],'reference')
    d=table(c,a)
    tasks={};mc=[]
    for t in TASKS:
        ids=[i for i,r in enumerate(records) if r['task']==t]
        n=len(ids)
        x=np.array([[metric_value(dict(task=t,**score_fields(records[i],known[i][j])))
                    for j in d[i]] for i in ids],float)
        if t!=WIKI:
            z=[x.mean(0)[None,:]]
            for j in range(0,B,50):
                ix=rng.integers(n,size=(50,n))
                z.append(x[ix].mean(1))
            est=np.concatenate(z)*100
            mc.append(est)
        else:
            group=np.unique([records[i]['document'] for i in ids],return_inverse=True)[1]
            n=int(group.max())+1
            sums=np.zeros((n,len(KEY)+1))
            np.add.at(sums,group,np.column_stack([x,[sum(records[i]['target_lengths']) for i in ids]]))
            w=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=B)])
            total=w@sums
            est=np.exp(total[:,:-1]/total[:,-1:])
        tasks[t]=dict(fidelity=fidelity(d[ids]),metrics=summarize(est))
    return dict(tasks=tasks,macro_accuracy_pp=summarize(np.mean(mc,axis=0)),mc_fidelity=fidelity(d[[i for i,r in enumerate(records) if r['task']!=WIKI]]))

def main():
    out=Path(sys.argv[1])
    rec=read(out/'evaluation.json')
    check(read(out/'status.json')['exit_code']==0 and rec['orders']==KEY[1:3],'run')
    check(sha(out/'private_decisions.npz')==rec['decisions_sha256'] and all(sha(ROOT/f)==h for f,h in rec['hashes'].items()),'hashes')
    data=np.load(out/'private_decisions.npz',allow_pickle=False)
    result=dict(c4=c4(data['c4']),historical=historical(data['historical']),seed=500581,bootstrap=B,
                evaluation_sha256=sha(out/'evaluation.json'),analysis_sha256=sha(Path(__file__)))
    ref=read(ROOT/'analysis/stage49_consensus_20261217.json')
    for k,tab in result['c4']['metrics'].items():
        check(abs(tab['teacher']['value']-ref['fresh']['unanimous'][k]['pooled']['policy']['estimate'])<1e-10,k)
    for k,tab in result['historical']['tasks'].items():
        check(abs(tab['metrics']['teacher']['value']-ref['historical']['tasks'][k]['unanimous']['value']*(1 if k==WIKI else 100))<1e-10,k)
    write(out/'quality.json',result)
    for m in result['c4']['metrics']:print(m,result['c4']['metrics'][m])
    for t,tab in result['historical']['tasks'].items():print(t,[round(r['value'],5) for r in tab['metrics'].values()])
    print('macro',result['historical']['macro_accuracy_pp'])
    print(result['c4']['fidelity'],result['historical']['mc_fidelity'])
if __name__=='__main__':main()
