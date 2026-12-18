"""Identical Stage54 prompts, task inputs, continuation lengths, batch shapes and scoring."""
from stage54_llama_core_v1 import *
from stage54_llama_tasks_v1 import PRE,mc
from stage55_evo_v2 import SEEDS
import json
FIT=ROOT/'runs/stage54_llama_fit_20261218_01'
EV=ROOT/'runs/stage54_llama_eval_20261218_02'
TASK=ROOT/'runs/stage54_llama_tasks_20261218_01'

def policies(run,lane):
    verify_run(run)
    if lane=='evo':
        masks={}
        for seed in SEEDS:
            rec=read(run/f'evo_{seed}.json')
            assert rec['verified_generations']==266 and rec['seed']==seed
            assert rec['trace']==sha(run/f'private_trace_{seed}.jsonl')
            masks[f'evo{seed}']=rec['skips']
    else:
        rec=read(run/'masks.json')
        assert lane=='rank' and rec['checked_against_direct'] and rec['script']==sha(ROOT/'tools/stage55_rank_v2.py')
        masks=rec['masks']
    for m in masks.values():assert len(set(m))==len(m)==20 and min(m)>=2 and max(m)<40
    return masks

def reference():
    f=PRE/'private_tasks.jsonl'
    assert sha(f)==read(PRE/'inputs.json')['sha256']
    prior={}
    for j in range(5):
        meta=read(TASK/f'mc_{j}.json')
        p=TASK/f'private_{j}.jsonl'
        assert sha(p)==meta['sha256'] and meta['sha_inputs']==sha(PRE/'inputs.json')
        assert meta['selection']==sha(FIT/'k20_selection.json')
        for i,a,_,_,v in map(json.loads,p.open()):
            assert i not in prior
            prior[i]=(a,v)
    assert len(prior)==14038
    c4=EV/'private_k20_scores.jsonl'
    assert sha(c4)==read(EV/'k20_audit.json')['scores']
    labels={r['sample']:r for r in map(json.loads,c4.open())}
    assert len(labels)==1024
    return prior,labels

@torch.no_grad()
def worker(rank,world,out,run,lane):
    d=start(rank,world,out,False)
    paths=policies(run,lane)
    prior,labels=reference()
    masks=masks_of(read(FIT/'k20_bank.json'))
    model=load_model();t=time.monotonic()
    rows=d['held'];checked=0
    q=out/f'private_results_{rank}.jsonl'
    count=0
    with q.open('x') as f:
        for j,(ix,x,p) in enumerate(batches(rows,128)):
            if j%world!=rank:continue
            full=logp(model,x,p,[])
            if j//world%8==0:
                ref=score(model,x,p,masks[0],full).tolist()
                assert np.allclose(ref,[labels[rows[i]['sample']]['values'][0] for i in ix],atol=1.e-6,rtol=0)
                checked+=1
            z=torch.stack([score(model,x,p,m,full) for m in paths.values()],1).tolist()
            for i,v in zip(ix,z,strict=True):
                f.write(json.dumps(['c4',rows[i]['sample'],v],allow_nan=False)+'\n')
        print(rank,'C4 done',round(time.monotonic()-t),flush=True)
        seen=set()
        for i,line in enumerate((PRE/'private_tasks.jsonl').open()):
            if i%world!=rank:continue
            r=json.loads(line)
            task=r['task']
            seq=[(torch.tensor([ids],device='cuda'),n) for ids,n in zip(r['sequence_ids'],r['target_lengths'],strict=True)]
            def value(m):
                v=mc.scores(model,seq,m)
                return mc.metric_value(dict(task=task,**mc.score_fields(r,v)))
            if task not in seen:
                a,expected=prior[i]
                assert abs(value(masks[a])-expected)<1e-6
                seen.add(task)
            f.write(json.dumps(['task',i,[value(m) for m in paths.values()]],allow_nan=False)+'\n')
            count+=1
            if count%500==0:
                f.flush();print(rank,count,round(time.monotonic()-t),flush=True)
    assert len(seen)==4 and checked>0
    write(out/f'quality_{rank}.json',dict(count=count,checked=checked,tasks=len(seen),scores=sha(q),
               program=sha(__file__),lane=lane,masks=paths,search=sha(run/'complete.json')))
if __name__=='__main__':
    run=Path(sys.argv[1]).resolve()
    for path in (run,EV,FIT,TASK):verify_run(path)
    launch(worker,run,sys.argv[2])
