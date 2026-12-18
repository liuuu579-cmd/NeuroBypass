"""Reconcile frozen routing, scoring, timing and search receipts."""
import json
from stage54_llama_core_v1 import *
def main():
    q=ROOT/'runs'
    search,fit,ev,rt=[q/('stage54_llama_'+name+'_20261218_'+('02' if name=='eval' else '01'))
                      for name in ('search','fit','eval','runtime')]
    for f in (search,fit,ev):verify_run(f)
    assert read(rt/'status.json')['exit_code']==0
    assert read(rt/'sources.json')['model']==read(BASE/'source.json')
    report=read(ROOT/'analysis/stage54_llama_results_20261218.json')
    d=data()
    log={}
    for k in KS:
        b=read(fit/f'k{k}_bank.json')
        assert b==read(search/f'k{k}_bank.json')
        m=read(fit/f'k{k}_selection.json')
        assert m['bank']==sha(fit/f'k{k}_bank.json')
        for ck in m['teachers']:assert sha(fit/ck['filename'])==ck['sha256']
        assert sha(fit/f'private_k{k}_compact.pt')==m['compact']['checkpoint']
        f=search/f'private_k{k}_costs.json'
        assert b['costs_sha256']==sha(f)
        costs=read(f)
        ids=set(map(int,costs))-set(d['selection_ids'])
        assert len(ids)==800 and set(d['train_ids'])<=ids
        mean=np.array([costs[str(i)] for i in sorted(ids)]).mean(0)
        assert mean.argmin()==b['fallback'] and np.allclose(mean,b['training800'],atol=1e-10,rtol=0)
        f=ev/f'private_k{k}_scores.jsonl'
        assert sha(f)==read(ev/f'k{k}_audit.json')['scores']
        rows={r['sample']:r for r in map(json.loads,f.open())}
        kl=0;fixed=0
        for r in d['held']:
            y=rows[r['sample']];a=y['choices'][-1]
            assert y['p']==r['p']
            kl+=y['values'][a][0]/1024
            fixed+=y['values'][b['fallback']][0]/1024
        ref=report['results'][str(k)]['kl']
        assert abs(kl-ref['trio']['estimate'])<1e-10 and abs(fixed-ref['static']['estimate'])<1e-10
        log[k]=dict(default=b['fallback'],bank=m['bank'],selection=sha(fit/f'k{k}_selection.json'),kl=kl,static=fixed)
        if k==20:expected=rows
    timing=read(rt/'runtime.json')
    assert timing['traces']==sha(rt/'private_runtime.json')
    rows=read(rt/'private_runtime.json')
    assert len(rows)==192 and len({(x['mode'],x['index'],x['repetition']) for x in rows})==192
    assert timing['checkpoint']==read(fit/'k20_selection.json')['compact']['checkpoint']
    default=log[20]['default']
    hashes={};equal=0
    for x in rows:
        r=d['held'][x['index']]
        assert x['p']==r['p']
        route={'static':default,'full':-1,'trio':expected[r['sample']]['choices'][-1]}[x['mode']]
        assert x['route']==route
        assert hashes.setdefault((x['index'],route),x['digest'])==x['digest']
        equal+=int(x['mode']=='trio' and route==default)
        assert x['kv']==(40 if route==-1 else 20)*(x['p']+63)*5120*4
    for mode,metrics in timing['summary'].items():
        part=[x for x in rows if x['mode']==mode]
        assert len(part)==64 and abs(4096/sum(x['seconds'] for x in part)-metrics['rate'])<1e-8
    assert equal==2*(32-timing['switches'])
    write(ROOT/'analysis/stage54_llama_audit_20261218.json',dict(passed=True,script=sha(__file__),
          c4=log,timing=sha(rt/'runtime.json'),verified_timing_rows=len(rows),
          static_dynamic_same_path_pairs=equal,correct_route_and_kv=True))
    print('verified',log,equal)
if __name__=='__main__':main()
