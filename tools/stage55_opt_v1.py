"""Score OPT literature masks on the exact Stage53 C4 sample. Historical task scores are reused."""
from stage53_evo_v1 import *
from horizontal_quality_v3 import pin_threads
import os
OLD29=ROOT/'runs/stage29_literature_20261113_01_main'
NAMES55={'sleb_nll_opt':'sleb','shortgpt_bi_opt':'shortgpt','shortened_ppl_opt':'shortened','shortened_ppl_plus':'shortened_plus'}
def policies():
    items=read(OLD29/'policies_002.json')
    masks={NAMES55[r['name']]:r['skips'] for r in items if r['name'] in NAMES55}
    assert len(masks)==4 and all(len(m)==len(set(m))==20 and min(m)>=2 for m in masks.values())
    old=next(r['skips'] for r in items if r['name']=='static_refined_bank_train800')
    assert sorted(old)==sorted(read(BANK)['routes'][1]['skips'])
    return masks
@torch.inference_mode()
def worker(rank,out):
    cpu=list(map(int,os.environ['NEUROBYPASS_CPU_IDS'].split(',')))[rank*10:(rank+1)*10]
    pin_threads(cpu);torch.set_num_threads(3);torch.cuda.set_device(rank)
    masks=policies()
    model=load_model()
    bank=read(BANK)['routes']
    path=out/f'private_c4_{rank}.jsonl'
    checks=0;n=0;t=time.monotonic()
    with path.open('x') as f:
        for i,(raw,prior) in enumerate(zip((S53/'private_inputs.jsonl').open(),(S53/'private_scores.jsonl').open(),strict=True)):
            if i%3!=rank:continue
            r=json.loads(raw);y=json.loads(prior);p=r['prompt_length']
            assert i==y['sample']==r['sample'] and digest(r['ids'])==y['extended_sequence_sha256']
            x=torch.tensor([r['ids']],device='cuda')
            teacher=continuation_logits(model,x,p,[]).log_softmax(-1)
            if n%128==0:
                j=y['compact'][1]
                v=measures(model,x,p,teacher,bank[j]['skips']).cpu().numpy()
                previous=np.array([y[k] for k in ('kl','nll')])[:,:,j].T
                assert np.allclose(v,previous,atol=1e-6,rtol=0)
                checks+=1
            z=torch.stack([measures(model,x,p,teacher,m).mean(0) for m in masks.values()]).tolist()
            f.write(json.dumps([i,z],allow_nan=False)+'\n')
            n+=1
            if n%256==0:print(rank,n,round(time.monotonic()-t),flush=True)
    write(out/f'worker_{rank}.json',dict(records=n,checks=checks,sha256=sha256(path)))
if __name__=='__main__':
    out=Path(os.environ['NEUROBYPASS_RUN_DIR'])
    assert int(os.environ['NEUROBYPASS_GPU_COUNT'])==3 and len(os.sched_getaffinity(0))==32
    evidence=verify()
    torch.multiprocessing.spawn(worker,args=(out,),nprocs=3)
    workers=[read(out/f'worker_{j}.json') for j in range(3)]
    assert verify()==evidence and sum(x['records'] for x in workers)==4096
    write(out/'audit.json',dict(masks=policies(),script=sha256(Path(__file__)),workers=workers,
         stage53=sha256(S53/'done.json'),stage29=sha256(OLD29/'policies_002.json')))
