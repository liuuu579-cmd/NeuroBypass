"""Recheck frozen OPT-6.7B routing decisions, scoring and paired task-level uncertainty."""
from stage57_eval_v1 import *
from stage57_search_v1 import training
from stage57_fit_v1 import DATA
from stage57_data_v1 import BASE
NAMES=('dense','fixed','dynamic')
def gather(run,rows,fit,default):
    assert read(run/'status.json')['exit_code']==0
    cfg=read(run/'complete.json')
    out={};test=[]
    for rank in range(cfg['world']):
        f=run/f'private_scores_{rank}.jsonl'
        rec=read(run/f'worker_{rank}.json')
        assert rec['scores']==sha(f) and rec['program']==sha(ROOT/'tools/stage57_eval_v1.py')
        assert rec['inputs']==sha(DATA57/'private_tasks.jsonl')
        assert rec['selection']==(sha(fit/'selection.json') if fit else None)
        test.extend(rec['checks'])
        for i,v,j,a,b in map(json.loads,f.open()):
            assert i not in out and i%cfg['world']==rank and len(a)==len(b)==len(rows[i]['seq'])
            assert np.isfinite([*a,*b]).all()
            if fit:
                assert len(v)==3 and all(0<=h<8 for h in v)
                assert rec['default']==default and j==(v[0] if len(set(v))==1 else default)
                if j==default:assert a==b
            else:assert not v and j==0 and a==b
            r=rows[i]
            out[i]=(prediction(r,a),prediction(r,b),v,j)
    assert sorted(out)==list(range(len(rows)))
    return out,dict(checks=len(test),agreed=sum(x['agree'] for x in test),max_error_per_token=max(x['max_per_token'] for x in test))
def main(search,fit,dense,run,dest):
    rows,cfg=inputs()
    for path in (search,fit,dense,run):assert read(path/'status.json')['exit_code']==0
    bank=read(search/'k7_bank.json');masks=masks_of(bank)
    assert bank==read(fit/'k7_bank.json')
    q=read(fit/'selection.json')
    assert q['bank']==sha(fit/'k7_bank.json') and q['compact']['checkpoint']==sha(fit/'private_k7_compact.pt')
    assert q['prompts_sha']==sha(DATA/'private_distill.pt')
    assert q['program']==sha(ROOT/'tools/stage57_fit_v1.py')
    assert sha(ROOT/'tools/stage57_search_v1.py')==read(search/'source.json')['program']
    cf=search/'private_k7_costs.json'
    assert sha(cf)==bank['costs_sha256']
    d=training()
    costs=read(cf)
    train=sorted(set(d['train'])-set(d['selection_ids']))
    avg=np.mean([costs[str(i)] for i in train],0)
    assert len(train)==800 and np.array_equal(avg,bank['training800'])
    default=int(avg.argmin())
    assert default==bank['fallback']==q['fallback']
    for item in q['teachers']:assert sha(fit/item['filename'])==item['sha256']
    a,ac=gather(dense,rows,None,0)
    b,bc=gather(run,rows,fit,default)
    result={};boot=np.zeros((5000,3))
    rng=np.random.default_rng(570581)
    for t,n in TASKS.items():
        ix=[i for i,r in enumerate(rows) if r['task']==t]
        assert len(ix)==n and [rows[i]['index'] for i in ix]==list(range(n))
        correct=np.asarray([[a[i][0],b[i][0],b[i][1]] for i in ix])==np.array([rows[i]['gold'] for i in ix])[:,None]
        choices=[b[i][3] for i in ix]
        freq=np.bincount(choices,minlength=8)
        disp=sum(len(set(b[i][2]))>1 for i in ix)
        vals=correct.mean(0)*100
        diff=correct[:,2].astype(int)-correct[:,1]
        wins=int((diff>0).sum());losses=int((diff<0).sum())
        assert wins+losses<=n-freq[default]
        # Paired bootstrap within each benchmark, equivalent multinomial over correctness triples.
        states,counts=np.unique(correct.astype(int),axis=0,return_counts=True)
        sample=rng.multinomial(n,counts/n,size=len(boot))@states*100/n
        boot+=sample/len(TASKS)
        result[t]=dict(n=n,metric=cfg['tasks'][t]['metric'],accuracy=dict(zip(NAMES,vals.tolist())),
            dynamic_gain_pp=float(vals[2]-vals[1]),ci95=np.quantile(sample[:,2]-sample[:,1],[.025,.975]).tolist(),
            wins=wins,losses=losses,uses=freq.tolist(),switches=int(n-freq[default]),disagreements=disp,
            changed_answers=sum(b[i][0]!=b[i][1] for i in ix))
    macro={k:float(np.mean([r['accuracy'][k] for r in result.values()])) for k in NAMES}
    totals={k:sum(r[k] for r in result.values()) for k in ['n','switches','wins','losses','changed_answers','disagreements']}
    summary=dict(model='facebook/opt-6.7b',layers=32,skip=7,paths=masks,default=default,params=q['compact']['parameters'],
        selected_epochs=[t['epoch'] for t in q['teachers']],macro=macro,tasks=result,totals=totals,
        routes=np.sum([r['uses'] for r in result.values()],axis=0).tolist(),
        gain_pp=macro['dynamic']-macro['fixed'],ci95=np.quantile(boot[:,2]-boot[:,1],[.025,.975]).tolist(),
        checks=dict(dense=ac,compressed=bc),paper_ref=dict(venue='ICML 2025 Table 3',dense=62.51,pudding=58.37),
        sources=dict(tasks=sha(DATA57/'inputs.json'),search=sha(search/'k7_bank.json'),fit=sha(fit/'selection.json'),
            report=sha(__file__),eval=sha(ROOT/'tools/stage57_eval_v1.py'),
            raw={f.parent.name+'/'+f.name:sha(f) for folder in (dense,run) for f in folder.glob('private_scores_*.jsonl')}))
    write(dest,summary)
    print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
