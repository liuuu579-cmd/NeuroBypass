"""Same-input paper comparisons. Bootstraps condition on all trained models and searches."""
from stage55_eval_v1 import ROOT,read,write,sha,Path,sys,np,json,verify_run,reference,PRE,TASK,FIT,EV,policies,mc,SEEDS
from stage55_opt_v1 import NAMES55,S53,OLD29
import stage51_evo_report_v1 as opt
import stage53_evo_v1 as history
import math
DIR=ROOT/'runs'
RANK=DIR/'stage55_rank_20261218_02'
EVO=DIR/'stage55_evo_20261218_02'
A=DIR/'stage55_eval_20261218_01'
B=DIR/'stage55_eval_20261218_02'
O=DIR/'stage55_opt_20261218_01'
DRAWS=5000
KEYS=['trio','evo266','evo579','evo580','evo581','sleb','shortgpt','shortened','shortened_plus']
def interval(x):
    return dict(estimate=float(x[0]),ci95=np.quantile(x[1:],[.025,.975]).tolist())
def contrast(draws,higher=True):
    assert draws.shape==(DRAWS+1,len(KEYS)) and np.isfinite(draws).all()
    return dict(metrics={k:interval(x) for k,x in zip(KEYS,draws.T)},
                advantage={k:interval((draws[:,0]-x)*(1 if higher else -1)) for k,x in zip(KEYS[1:],draws.T[1:])})
def assemble(cols):
    cols['evo266']=np.mean([cols[f'evo{s}'] for s in SEEDS],axis=0)
    x=np.stack([cols[k] for k in KEYS],axis=1)
    assert np.isfinite(x).all()
    return x
def tasks(rows,cols):
    rng=np.random.default_rng(550579)
    x=assemble(cols)
    assert x.shape==(len(rows),len(KEYS))
    out={};samples=[]
    for task in mc.TASKS:
        ids=[i for i,r in enumerate(rows) if r['task']==task]
        y=x[ids]
        assert np.isin(np.delete(y,1,axis=1),[0,1]).all()
        patterns,cnt=np.unique(y,axis=0,return_counts=True)
        w=rng.multinomial(len(ids),cnt/len(ids),size=DRAWS)
        draws=np.vstack((y.mean(0),w@patterns/len(ids)))*100
        samples.append(draws)
        out[task]=dict(n=len(ids),**contrast(draws))
    out['macro']=contrast(np.mean(samples,axis=0))
    assert sum(out[k]['n'] for k in mc.TASKS)==13147
    ids=[i for i,r in enumerate(rows) if r['task']==mc.WIKI]
    assert len(ids)+13147==len(rows)
    docs=sorted(set(rows[i]['document'] for i in ids))
    z=np.zeros((len(docs),len(KEYS)+1))
    for i in ids:
        j=docs.index(rows[i]['document'])
        z[j,0]+=rows[i]['target_lengths'][0];z[j,1:]+=x[i]
    w=np.vstack((np.ones(len(docs)),rng.multinomial(len(docs),np.full(len(docs),1/len(docs)),size=DRAWS)))
    total=w@z
    nll=total[:,1:]/total[:,:1]
    out['wiki']=dict(documents=len(docs),windows=len(ids),tokens=int(total[0,0]),
                ppl={k:float(np.exp(v)) for k,v in zip(KEYS,nll[0])},nll=contrast(nll,False))
    return out
def continuation(p,cols):
    rng=np.random.default_rng(550580)
    x=assemble(cols)
    assert x.shape==(len(p),len(KEYS),2) and (x>0).all()
    strata=[]
    for length in [64,128,256,512]:
        group=x[np.array(p)==length];n=len(group)
        assert n==len(p)//4
        w=np.vstack((np.ones(n),rng.multinomial(n,np.full(n,1/n),size=DRAWS)))/n
        strata.append((w@group.reshape(n,-1)).reshape(DRAWS+1,len(KEYS),2))
    z=np.mean(strata,axis=0)
    return dict(n=len(x),kl=contrast(z[:,:,0],False),nll=contrast(z[:,:,1],False))
def opt_tasks():
    old=read(ROOT/'analysis/stage51_evo_20261217.json')
    assert sha(opt.HIST)==read(OLD29/'quality_receipt_002.json')['private_quality_sha256']
    rows,base=opt.reference()
    cols={v:base[k][:,0] for k,v in NAMES55.items()}
    cols['trio']=base['trio'][:,0]
    for s,run in zip(SEEDS,history.RUNS):cols[f'evo{s}']=opt.summary(run,s,rows)[0][:,1]
    out=tasks(rows,cols)
    for k,name in list(NAMES55.items())+[('trio','trio'),('evo266','evo266')]:
        for t in ['macro',*mc.TASKS]:
            assert abs(out[t]['metrics'][name]['estimate']-old['results'][t]['values'][k]['estimate'])<1e-8
        assert abs(out['wiki']['ppl'][name]-old['results'][mc.WIKI]['values'][k]['ppl'])<1e-6
    return out
def opt_c4():
    assert read(O/'status.json')['exit_code']==0
    audit=read(O/'audit.json')
    assert audit['stage53']==sha(S53/'done.json') and audit['stage29']==sha(OLD29/'policies_002.json')
    assert audit['script']==sha(ROOT/'tools/stage55_opt_v1.py')
    s=DIR/'stage53_evo_20261217_01'
    f=s/'private_evo.jsonl'
    a=read(s/'receipt.json')
    assert a['sha256']==sha(f) and a['passed'] and a['stage53']==audit['stage53']
    assert a['masks'][3:]==[read(run/'search.json')['skips266'] for run in history.RUNS]
    assert sha(S53/'private_scores.jsonl')==read(S53/'done.json')['scores']
    labels=list(map(json.loads,(S53/'private_scores.jsonl').open()))
    raw=list(map(json.loads,f.open()))
    assert len(raw)==len(labels)==4096 and all(i==r['sample']==q[0] for i,(r,q) in enumerate(zip(labels,raw)))
    cols={f'evo{seed}':np.array([r[1][j+3] for r in raw]) for j,seed in enumerate(SEEDS)}
    cols['trio']=np.array([[np.mean(np.array(r[m])[:,r['compact'][1]]) for m in ('kl','nll')] for r in labels])
    new={}
    for j,stamp in enumerate(audit['workers']):
        path=O/f'private_c4_{j}.jsonl'
        assert stamp['sha256']==sha(path)
        for i,z in map(json.loads,path.open()):
            assert i%3==j and i not in new
            new[i]=z
    assert len(new)==4096
    cols.update({k:np.array([new[i][j] for i in range(4096)]) for j,k in enumerate(audit['masks'])})
    out=continuation([r['prompt_length'] for r in labels],cols)
    old=read(ROOT/'analysis/stage53_evo_20261217.json')['results']
    for m in ['kl','nll']:
        for k in ['trio','evo266']:assert abs(out[m]['metrics'][k]['estimate']-old[m][k]['estimate'])<1e-8
    return out
def llama():
    for run in (A,B,TASK,EV,FIT):verify_run(run)
    prior,labels=reference()
    rows=list(map(json.loads,(PRE/'private_tasks.jsonl').open()))
    tc={'trio':np.array([prior[i][1] for i in range(len(rows))])}
    ids=sorted(labels)
    cc={'trio':np.array([labels[i]['values'][labels[i]['choices'][-1]] for i in ids])}
    for path,run,lane in [(A,RANK,'rank'),(B,EVO,'evo')]:
        masks=policies(run,lane)
        items={'task':{},'c4':{}}
        world=read(path/'complete.json')['world']
        for j in range(world):
            meta=read(path/f'quality_{j}.json')
            f=path/f'private_results_{j}.jsonl'
            assert meta['scores']==sha(f) and meta['lane']==lane and list(meta['masks'].items())==list(masks.items())
            assert meta['tasks']==4 and meta['checked']>0 and meta['program']==sha(ROOT/'tools/stage55_eval_v1.py')
            for t,i,v in map(json.loads,f.open()):
                assert i not in items[t] and len(v)==len(masks)
                items[t][i]=v
        assert sorted(items['c4'])==ids and sorted(items['task'])==list(range(len(rows)))
        for j,k in enumerate(masks):
            tc[k]=np.array([items['task'][i][j] for i in range(len(rows))])
            cc[k]=np.array([items['c4'][i][j] for i in ids])
    t=tasks(rows,tc)
    s=continuation([labels[i]['p'] for i in ids],cc)
    old=read(ROOT/'analysis/stage54_llama_expanded_20261218.json')['results']
    assert abs(t['macro']['metrics']['trio']['estimate']-old['macro']['trio']['estimate']*100)<1e-8
    assert abs(t['wiki']['ppl']['trio']-old[mc.WIKI]['ppl']['trio'])<1e-8
    assert abs(s['kl']['metrics']['trio']['estimate']-read(ROOT/'analysis/stage54_llama_results_20261218.json')['results']['20']['kl']['trio']['estimate'])<1e-8
    return t,s
def main():
    tasks_opt=opt_tasks()
    c4_opt=opt_c4()
    tasks_llama,c4_llama=llama()
    final={}
    for name,t,c,calib in [
        ('OPT-13B',tasks_opt,c4_opt,[read(f/'search.json')['kl266'] for f in history.RUNS]),
        ('Llama-2-13B',tasks_llama,c4_llama,[read(EVO/f'evo_{seed}.json')['full_kl'] for seed in SEEDS])]:
        seed=SEEDS[int(np.argmin(calib))]
        final[name]=dict(tasks=t,c4=c,evo_calibration_kl=dict(zip(SEEDS,calib)),best_calibration_seed=seed)
        print(name,seed,t['macro']['advantage']['evo266'],c['kl']['advantage']['evo266'])
        for key in KEYS:print(key,*[round(x['metrics'][key]['estimate'],6) for x in [t['macro'],c['kl'],c['nll']]],round(t['wiki']['ppl'][key],5))
    write(Path(sys.argv[1]),dict(bootstrap=DRAWS,task_seed=550579,c4_seed=550580,results=final,script=sha(__file__),
        receipts={folder.name:sha(folder/f) for folder,f in [(A,'complete.json'),(B,'complete.json'),(O,'audit.json'),
        (RANK,'masks.json'),(EVO,'complete.json'),(EV,'k20_audit.json'),(TASK,'complete.json')]}))
if __name__=='__main__':main()
