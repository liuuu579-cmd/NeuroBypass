"""Additional exploratory comparison of frozen EvoPress snapshots on Stage53."""
from stage53_frozen_v1 import *
from stage51_evo_v1 import validate_trace,calibration,CFG
from prompt_fixed_core_v1 import continuation_logits
from continuation_stability_core_v1 import token_metrics
S53=ROOT/'runs/stage53_frozen_20261217_01'
RUNS=[ROOT/f'runs/stage51_evo_{s}_20261217_01' for s in SEEDS]

def verify():
    items=[]
    for seed,out in zip(SEEDS,RUNS):
        cfg=read(out/'protocol.json')
        r=read(out/'search.json')
        path=out/'trace.jsonl'
        require(r['trace_sha256']==sha256(path) and cfg['seed']==r['seed']==seed and cfg['config']==CFG
                and cfg['train_hash']==sha(calibration().tobytes()),'trace')
        winners=validate_trace(list(map(json.loads,path.open())),seed)
        require(all(winners[g]==r['skips'+str(g)] for g in [64,266]),'snapshots')
        items.append(sha256(out/'search.json'))
    done=read(S53/'done.json')
    cfg=read(S53/'protocol.json')
    require(done['passed'] and read(S53/'status.json')['exit_code']==0 and done['protocol']==sha256(S53/'protocol.json')
            and cfg['prompts']==sha256(S53/'private_inputs.jsonl') and done['scores']==sha256(S53/'private_scores.jsonl'),'data')
    for f in MODEL.glob('pytorch_model-*.bin'):
        require(sha256(f)==PRO['source_sha256'][str(f)],'model')
    return items

def measures(model,x,p,teacher,mask):
    kl,nll=token_metrics(continuation_logits(model,x,p,mask),teacher,x[:,p:])
    v=torch.stack([kl,nll],1).reshape(4,32,2).mean(1).double()
    require(torch.isfinite(v).all(),'finite')
    return v

@torch.inference_mode()
def main():
    out=start()
    evidence=verify()
    masks=[read(run/'search.json')['skips'+str(g)] for g in [64,266] for run in RUNS]
    model=load_model()
    path=out/'private_evo.jsonl'
    replay=0
    bank=read(BANK)['routes']
    t=time.monotonic()
    with path.open('x') as f:
        for i,(r,y) in enumerate(zip(map(json.loads,(S53/'private_inputs.jsonl').open()),
                map(json.loads,(S53/'private_scores.jsonl').open()),strict=True)):
            p=r['prompt_length']
            require(i==y['sample']==r['sample'] and digest(r['ids'])==y['extended_sequence_sha256'],'id')
            x=torch.tensor([r['ids']],device='cuda')
            teacher=continuation_logits(model,x,p,[]).log_softmax(-1)
            if i%128==0:
                j=i//128%8
                v=measures(model,x,p,teacher,bank[j]['skips']).cpu().numpy()
                prior=np.array([y[k] for k in ('kl','nll')])[:,:,j].T
                require(np.allclose(v,prior,atol=1e-6,rtol=0),'metric replay')
                replay+=1
            results=torch.stack([measures(model,x,p,teacher,mask).mean(0) for mask in masks]).cpu().tolist()
            f.write(json.dumps([i,results],allow_nan=False)+'\n')
            if (i+1)%128==0:
                f.flush();print(i+1,round(time.monotonic()-t,2))
            del teacher
    require(i+1==4096 and replay==32 and evidence==verify(),'coverage')
    write(out/'receipt.json',dict(passed=True,checks=replay,records=i+1,seeds=SEEDS,masks=masks,
        order='g64 seeds 579 580 581 then g266 seeds 579 580 581. Each mask KL, NLL averaged over all 128 targets.',
        evidence=evidence,stage53=sha256(S53/'done.json'),sha256=sha256(path),script=sha256(__file__)))
if __name__=='__main__':main()
