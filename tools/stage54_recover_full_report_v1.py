"""Validate fixed-policy historical task coverage; bootstrap questions within tasks."""
from stage54_recover_full_v1 import *
from stage47_bank_report_v1 import verify
from stage50_data_v1 import S47
import sys
LABELS=['static_before','trio_before','static_after','forced_static_after_trio_training','trio_after']
def summarize(x):
    def summary(a):
        return dict(value=float(a[0]),ci95=np.quantile(a[1:],[.025,.975]).tolist())
    a,b,c,d,e=x.T
    return dict(scores=dict(zip(LABELS,x[0].tolist())),differences={k:summary(v) for k,v in dict(
        trio_minus_static_after=e-c,trio_minus_static_before=b-a,trio_recovery=e-b,static_recovery=c-a,
        same_weight_routing=e-d,fixed_path_training=d-c).items()})
def main(out,dest):
    done=read(out/'done.json')
    assert read(out/'status.json')['exit_code']==0 and sha256(out/'protocol.json')==done['protocol']
    cfg=read(out/'protocol.json')
    assert cfg['program']==sha256(ROOT/'tools/stage54_recover_full_v1.py')
    assert cfg['train']==read(TRAIN/'done.json') and cfg['inputs']==sha256(INPUT)
    assert cfg['decisions']==sha256(EV/'private_decisions.npz')
    routes=np.load(EV/'private_decisions.npz')['historical'][:,1]
    records,known,*_=verify(S47,'complete')
    assert len(records)==len(routes)==13893
    raw={}
    for rank,h in enumerate(done['workers']):
        f=out/f'private_full_{rank}.jsonl'
        assert h['sha256']==sha256(f)
        for i,j,a,b,c in map(json.loads,f.open()):
            assert i%N==rank and i not in raw and j==routes[i] and (j!=1 or b==c)
            r=records[i]
            def baseline(k):
                return metric_value(dict(task=r['task'],**score_fields(r,known[i][k])))
            raw[i]=[baseline(1),baseline(j),a,b,c]
    assert len(raw)==len(records)
    report={};draws=[];rng=np.random.default_rng(540585)
    for task in (*TASKS,WIKI):
        ix=[i for i,r in enumerate(records) if r['task']==task]
        x=np.array([raw[i] for i in ix])
        assert np.isfinite(x).all()
        if task==WIKI:
            den=sum(records[i]['target_lengths'][0] for i in ix)
            nll=x.sum(0)/den
            info=dict(tokens=den,nll=dict(zip(LABELS,nll.tolist())),ppl=dict(zip(LABELS,np.exp(nll).tolist())))
        else:
            assert np.isin(x,[0,1]).all()
            patterns,cnt=np.unique(x,axis=0,return_counts=True)
            w=rng.multinomial(len(x),cnt/len(x),size=5000)
            values=np.vstack((x.mean(0),w@patterns/len(x)))
            draws.append(values)
            info=summarize(values)
            info['correct']=dict(zip(LABELS,x.sum(0).tolist()))
        info.update(n=len(ix),switches=int((routes[ix]!=1).sum()))
        report[task]=info
    report['macro']=summarize(np.mean(draws,axis=0))
    assert abs(report['macro']['scores']['trio_before']-.53893)<1e-5
    assert abs(report['macro']['scores']['static_before']-.54103)<1e-5
    write(dest,dict(results=report,run=out.name,program=sha256(Path(__file__)),protocol=cfg,
                    verified_pilot=sum(x['checked'] for x in done['workers']),bootstrap=5000,seed=540585))
    print(report['macro'],report[WIKI])
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
