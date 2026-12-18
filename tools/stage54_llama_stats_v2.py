"""Stratified document bootstrap, route randomization, paired question bootstrap."""
import json
from stage54_llama_core_v1 import *
from stage54_llama_mc_v1 import TASKS,metric_value
R=5000
def ci(x):
    return dict(estimate=float(x[0]),ci95=np.quantile(x[1:],[.025,.975]).tolist())
def metrics(z,picks,default,p):
    t,v=picks[:,-2:].T
    for i,actual in [(0,t),(3,v)]:
        a=picks[:,i:i+3]
        assert np.array_equal(actual,np.where((a==a[:,:1]).all(1),a[:,0],default))
    names=['trio','teacher','static','oracle','shuffled','static_minus_trio','shuffle_minus_trio','teacher_minus_trio']
    rng=np.random.default_rng(540581)
    perm=np.random.default_rng(540582)
    null=np.zeros(9999);res={}
    assert z.shape==(1024,8,2) and np.isfinite(z).all()
    parts=[];breakdown={}
    for length in [64,128,256,512]:
        ix=p==length
        n=int(ix.sum());assert n==256
        obs=v[ix];o=t[ix];row=np.arange(n)
        w=np.vstack((np.ones(n),rng.multinomial(n,np.full(n,1/n),size=R)))/n
        here=[]
        for j in range(2):
            scores=z[ix,:,j]
            y=scores[row,obs]
            a=w@np.column_stack([y,scores[row,o],scores[:,default],scores.min(1)])
            b=((w@scores)*(w@np.eye(8)[obs])).sum(1)
            assert np.isclose(b[0],scores[:,obs].mean())
            here.append(np.column_stack([a,b,a[:,2]-a[:,0],b-a[:,0],a[:,1]-a[:,0]]))
            if j==0:
                for i in range(len(null)):null[i]+=scores[row,perm.permutation(obs)].mean()/4
        parts.append(np.stack(here))
        breakdown[length]=dict(zip(names,here[0][0].tolist()))
    for name,part in zip(('kl','nll'),np.mean(parts,axis=0)):
        res[name]={k:ci(v) for k,v in zip(names,part.T)}
    res['one_sided_p']=float((1+np.count_nonzero(null<=res['kl']['trio']['estimate']+1.e-12))/10000)
    res['kl_by_length']=breakdown
    res['switches']=int((v!=default).sum())
    res['agreement']=float(np.mean(t==v))
    res['histograms']={k:np.bincount(picks[:,i],minlength=8).tolist() for i,k in enumerate(
         ['teacher1','teacher2','teacher3','student1','student2','student3','teacher','trio'])}
    return res

def mc(folder):
    pub=read(folder/'stage54_llama_mc.json')
    f=folder/'private_stage54_llama_mc.jsonl'
    assert sha(f)==pub['private_scores_sha256']
    rows=list(map(json.loads,f.open()))
    assert len(rows)==512
    rng=np.random.default_rng(540583)
    parts=[];count=collections.Counter()
    for task in TASKS:
        group=[r for r in rows if r['task']==task]
        def acc(r,method):return metric_value(dict(task=task,**r['results'][method]))
        diff=np.array([acc(r,'trio')-acc(r,'static') for r in group],dtype=float)
        assert diff.shape==(128,) and np.isin(diff,[-1.,0.,1.]).all()
        count.update(dict(wins=int((diff>0).sum()),losses=int((diff<0).sum()),
                          switches=sum(r['routes']['static']!=r['routes']['trio'] for r in group)))
        parts.append(np.r_[diff.mean(),rng.choice(diff,size=(R,len(diff))).mean(1)])
    gap=ci(np.mean(parts,axis=0))
    m=pub['methods']
    assert np.isclose(gap['estimate'],m['trio']['mc_macro_accuracy']-m['static']['mc_macro_accuracy'])
    return dict(compare=dict(gap,**count),results={k:dict(accuracy=v['mc_macro_accuracy'],
                  ppl=v['wikitext_conditional']['conditional_ppl']) for k,v in m.items()})

def main(fit,ev,output):
    verify_run(fit);verify_run(ev)
    d=data()
    result={}
    for k in KS:
        audit=read(ev/f'k{k}_audit.json')
        path=ev/f'private_k{k}_scores.jsonl'
        assert sha(path)==audit['scores'] and audit['fit']==sha(fit/f'k{k}_selection.json')
        cfg=read(fit/f'k{k}_selection.json')
        assert cfg['bank']==sha(fit/f'k{k}_bank.json')
        bank=read(fit/f'k{k}_bank.json')
        rows=list(map(json.loads,path.open()))
        assert len(rows)==1024 and {r['sample']:r['p'] for r in rows}=={r['sample']:r['p'] for r in d['held']}
        z=np.array([r['values'] for r in rows]);p=np.array([r['p'] for r in rows])
        picks=np.array([r['choices'] for r in rows])
        assert picks.shape==(1024,8) and np.min(picks)>=0 and np.max(picks)<8
        res=metrics(z,picks,bank['fallback'],p)
        res.update(full_nll=np.mean([r['full_nll'] for r in rows]).item(),mc=mc(ev/f'k{k}_mc'),
                   fallback=bank['fallback'],resident=bank['resident'],teachers=[r['epoch'] for r in cfg['teachers']],
                   student=cfg['compact']['best'],masks=masks_of(bank))
        result[k]=res
        print(k,res['switches'],res['kl'],res['one_sided_p'],res['mc'])
    write(output,dict(bootstrap=R,permutations=9999,model='Llama 2 13B Base',results=result,
        source_sha256=sha(__file__),eval_sources=sha(ev/'sources.json'),fit_sources=sha(fit/'sources.json')))
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
