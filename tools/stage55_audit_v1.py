"""Audit physical masks, timings, matched inputs, selection, and macro statistics."""
from stage55_paper_v1 import *
from stage55_opt_v1 import policies as opt_policies
from stage51_evo_v1 import validate_trace
from stage55_evo_v2 import calibration
from stage54_llama_core_v1 import data
import hashlib
from collections import Counter
def audit(model,metrics,index):
    path=DIR/f'stage55_speed_20261218_0{index}'
    meta=read(path/'speed.json')
    assert read(path/'status.json')['exit_code']==0
    assert meta['script']==sha(ROOT/'tools/stage55_speed_v1.py')
    assert sha(path/'private_timings.json')==meta['timings']
    s=metrics['best_calibration_seed']
    assert meta['seed']==s==min(SEEDS,key=lambda j:metrics['evo_calibration_kl'][str(j)])
    if index==1:
        baseline=opt_policies()
        baseline['evo']=read(history.RUNS[SEEDS.index(s)]/'search.json')['skips266']
        assert meta['dynamic_checkpoint']==read(ROOT/'analysis/stage54_opt_results_20261218.json')['results']['20']['metadata']['checkpoint_sha256']
        assert read(O/'audit.json')['masks']==opt_policies()
        checked=0
        for v in map(json.loads,opt.HIST.open()):
            if v['policy'] in NAMES55:
                assert sorted(v['skips'])==sorted(baseline[NAMES55[v['policy']]])
                checked+=1
        assert checked==4*13893
    else:
        baseline=policies(RANK,'rank')
        baseline['evo']=policies(EVO,'evo')[f'evo{s}']
        assert meta['dynamic_checkpoint']==read(FIT/'k20_selection.json')['compact']['checkpoint']
        assert baseline['shortened']==baseline['shortened_plus']
        for j in range(3):
            for _,_,values in map(json.loads,(A/f'private_results_{j}.jsonl').open()):
                assert values[2]==values[3]
    assert baseline==meta['masks']
    records=read(path/'private_timings.json')
    assert len(records)==384
    expected=sorted({(r['index'],r['p']) for r in records})
    assert len(expected)==32 and Counter(p for i,p in expected)=={p:8 for p in [64,128,256,512]}
    assert meta['tokens']==64 and meta['repetitions']==2
    for method,summary in meta['summary'].items():
        a=[r for r in records if r['mode']==method]
        assert len(a)==64
        assert all(sorted((r['index'],r['p']) for r in a if r['rep']==rep)==expected for rep in (0,1))
        assert all(r['kv']==20*(r['p']+63)*5120*4 for r in a)
        assert all(len({r['digest'] for r in a if r['index']==j})==1 for j,_ in expected)
        assert abs(4096/sum(r['seconds'] for r in a)-summary['rate'])<1.e-9
        assert abs(max(r['peak'] for r in a)/2**30-summary['peak_gib'])<1.e-9
        assert abs(meta['summary']['trio']['rate']/summary['rate']-summary['trio_over_method'])<1.e-9
    t=metrics['tasks']
    for method in KEYS:
        acc=sum(t[k]['metrics'][method]['estimate'] for k in mc.TASKS)/3
        assert abs(acc-t['macro']['metrics'][method]['estimate'])<1.e-8
        assert abs(np.log(t['wiki']['ppl'][method])-t['wiki']['nll']['metrics'][method]['estimate'])<1.e-8
    return dict(seed=s,timing_rows=len(records),matched_prompts=32,sha256=sha(path/'speed.json'),
                identical_masks=True,tasks=13147,c4=metrics['c4']['n'])
def main():
    file=ROOT/'analysis/stage55_paper_20261218.json'
    result=read(file)
    assert result['script']==sha(ROOT/'tools/stage55_paper_v1.py')
    checks={k:audit(k,result['results'][k],j) for j,k in enumerate(['OPT-13B','Llama-2-13B'],1)}
    h=hashlib.sha256(calibration(data()).tobytes()).hexdigest()
    for s in SEEDS:
        pro=read(EVO/f'protocol_{s}.json')
        assert pro['train_sha256']==h and pro['seed']==s
        winners=validate_trace(list(map(json.loads,(EVO/f'private_trace_{s}.jsonl').open())),s)
        assert winners[266]==read(EVO/f'evo_{s}.json')['skips']
    write(ROOT/'analysis/stage55_audit_20261218.json',dict(checks=checks,passed=True,report=sha(file),
        replayed_search_seeds=list(SEEDS),program=sha(__file__)))
    print('OK',checks)
if __name__=='__main__':main()
