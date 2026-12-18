"""Complete missing K20 Llama task paths at the original per-option precision."""
from stage54_llama_tasks_v1 import PRE,mc
from stage54_llama_core_v1 import *
import json
FIT=ROOT/'runs/stage54_llama_fit_20261218_01'
OLD=ROOT/'runs/stage54_llama_tasks_20261218_01'
EVAL=ROOT/'runs/stage54_llama_eval_20261218_02'

def previous():
    records={}
    for f in sorted(OLD.glob('mc_*.json')):
        path=OLD/('private_'+f.stem.split('_')[1]+'.jsonl')
        assert sha(path)==read(f)['sha256']
        for i,j,s,a,b in map(json.loads,path.open()):
            assert i not in records and (j in (0,3) and b==(s if j==3 else a))
            records[i]=(j,a,s)
    assert sorted(records)==list(range(14038))
    return records

@torch.inference_mode()
def worker(rank,world,out):
    d=start(rank,world,out,False)
    bank=read(FIT/'k20_bank.json')
    assert sha(FIT/'k20_bank.json')==read(FIT/'k20_selection.json')['bank']
    masks=masks_of(bank)+[bank['greedy_skips']]
    assert bank['fallback']==3 and all(len(set(m))==20 for m in masks)
    model=load_model()
    old=previous()
    path=PRE/'private_tasks.jsonl'
    assert sha(path)==read(PRE/'inputs.json')['sha256']
    if rank==0:
        records=d['held']
        c4=EVAL/'private_k20_scores.jsonl'
        assert sha(c4)==read(EVAL/'k20_audit.json')['scores']
        ref={a['sample']:a['values'][0] for a in map(json.loads,c4.open())}
        values={}
        for ix,x,p in batches(records,128):
            teacher=logp(model,x,p,[])
            z=score(model,x,p,masks[-1],teacher)
            if len(values)<32:
                actual=score(model,x,p,masks[0],teacher)
                assert np.allclose(actual.tolist(),[ref[records[i]['sample']] for i in ix],atol=1.e-6,rtol=0)
            for i,y in zip(ix,z.tolist(),strict=True):values[records[i]['sample']]=y
        assert len(values)==1024
        write(out/'private_greedy.json',values)
        print('greedy C4',np.mean(list(values.values()),0),flush=True)
    dest=out/f'private_mc_{rank}.jsonl'
    checked=0
    t=time.monotonic()
    with dest.open('x') as f:
        n=0
        for i,line in enumerate(path.open()):
            if i%world!=rank:continue
            r=json.loads(line)
            seq=[(torch.tensor([ids],device='cuda'),k) for ids,k in zip(r['sequence_ids'],r['target_lengths'],strict=True)]
            def evaluate(j):
                a=mc.scores(model,seq,masks[j])
                return mc.metric_value(dict(task=r['task'],**mc.score_fields(r,a)))
            _,a,b=old[i]
            row={0:a,3:b}
            if n%256==0:
                assert a==evaluate(0) and b==evaluate(3)
                checked+=1
            for j in (1,2,4,5,6,7,8):row[j]=evaluate(j)
            f.write(json.dumps([i,[row[j] for j in range(9)]],allow_nan=False)+'\n')
            n+=1
            if n%250==0:
                f.flush()
                print(rank,n,round(time.monotonic()-t),flush=True)
    write(out/f'shard_{rank}.json',dict(rows=n,checks=checked,sha256=sha(dest),script=sha(__file__),
           source=sha(path),bank=sha(FIT/'k20_bank.json')))
if __name__=='__main__':launch(worker)
