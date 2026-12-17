"""Stage54 OPT: rebuild train-only 800 controls, collect K16 and K24 prompt-matched scores."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
os.environ.update(HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',CUDA_CACHE_DISABLE='1')
import time,json,hashlib
import numpy as np
import torch
from pathlib import Path
from stage50_data_v1 import ROOT,MODEL,PRO,read,write,require,sha256,Records
from stage51_evo_v1 import load_model
from horizontal_quality_v3 import pin_threads
from prompt_fixed_core_v1 import continuation_logits
from continuation_stability_core_v1 import digest,token_metrics
S19=ROOT/'runs/stage19_parallel_20261112_03_codebook'
S20=ROOT/'runs/stage20_codebook_refine_20261112_02_main'
S53=ROOT/'runs/stage53_frozen_20261217_01'
KS=(16,20,24)
NEW=(16,24)
BANKS={k:S19/f'k{k}_b08_bank.json' for k in KS}
REPS=512
DRAWS=540579
def data():
    cfg=read(S20/'protocol.json')
    d=Records(cfg['data_run'])
    ids=cfg['train_ids']
    require(sorted(ids)==sorted(r['sample'] for r in d.rows if r['split']=='train') and len(ids)==800,'TRAIN800')
    for f,h in d.manifest['arrays_sha256'].items():
        require(PRO['source_sha256'][str(Path(cfg['data_run'])/f)]==h,'arrays')
    return d,ids

def prompts():
    rows=list(map(json.loads,(S53/'private_inputs.jsonl').open()))
    done=read(S53/'done.json')
    require(sha256(S53/'protocol.json')==done['protocol'] and done['passed'] and
        sha256(S53/'private_inputs.jsonl')==read(S53/'protocol.json')['prompts'] and
        sha256(S53/'private_scores.jsonl')==done['scores'],'Stage53')
    rng=np.random.default_rng(DRAWS)
    chosen=[]
    for p in [64,128,256,512]:
        eligible=[r['sample'] for r in rows if r['prompt_length']==p]
        require(len(eligible)==1024,'stratum')
        chosen.extend(rng.choice(eligible,REPS,replace=False).tolist())
    rng.shuffle(chosen)
    require(len(set(chosen))==4*REPS,'duplicates')
    for i in chosen:
        r=rows[i];p=r['prompt_length']
        require(r['sample']==i and digest(r['ids'][:p])==r['prompt_sha256']
                and digest(r['ids'])==r['extended_sequence_sha256'],'identity')
    return rows,chosen

def banks():
    masks={}
    for k,path in BANKS.items():
        b=read(path)
        masks[k]=[r['skips'] for r in b['routes']]
        require(b['training_documents']==256 and b['coverage_greedy'] and b['train_best_index']==0
                and len(set(map(tuple,masks[k])))==8 and all(len(m)==len(set(m))==k and min(m)>=2 and max(m)<40 for m in masks[k]),'bank')
    require(sha256(BANKS[20])==PRO['bank_sha256'],'K20')
    return masks

def scores(model,ids,p,mask,teacher):
    z=continuation_logits(model,ids,p,mask)
    kl,nll=token_metrics(z,teacher,ids[:,p:])
    return kl,nll

@torch.inference_mode()
def worker(rank,out):
    cpus=list(map(int,os.environ['NEUROBYPASS_CPU_IDS'].split(',')))[rank*10:(rank+1)*10]
    pin_threads(cpus)
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    torch.cuda.set_device(rank)
    device=f'cuda:{rank}'
    d,train=data(); rows,chosen=prompts();masks=banks()
    old=read(S19/'private_costs.json')
    oldtrain=set(read(S19/'protocol.json')['train_ids'])
    oldeval=list(map(json.loads,(S53/'private_scores.jsonl').open()))
    t=time.monotonic()
    model=load_model()
    err=[]
    def forward(x,p):
        ids=torch.tensor(x,device=device,dtype=torch.long)[None]
        return ids,continuation_logits(model,ids,p,[]).log_softmax(-1)
    def calibrate(i):
        raw,p=d[i]
        ids,teacher=forward(raw,p)
        results={}
        for k in NEW:
            results[str(k)]=[scores(model,ids,p,m,teacher)[0].double().mean().item() for m in masks[k]]
            if i in oldtrain:
                v=np.abs(np.array(results[str(k)])-old[f'k{k}_b08'][str(i)]).max()
                require(v<1.e-6,'train replay')
                err.append(float(v))
        return results
    # Always score a known train document first, before computing new training labels.
    calibrate(sorted(oldtrain)[rank])
    train_file=out/f'private_train_{rank}.jsonl'
    with train_file.open('x') as f:
        for q,i in enumerate(train[rank::3],1):
            if i in oldtrain:
                vals={str(k):old[f'k{k}_b08'][str(i)] for k in NEW}
                if q%9==0:calibrate(i)
            else:
                vals=calibrate(i)
            f.write(json.dumps([i,vals],allow_nan=False)+'\n')
            if q%32==0:print('TRAIN',rank,q,round(time.monotonic()-t,1),flush=True)
    print('train complete',rank,len(err),flush=True)
    test_file=out/f'private_eval_{rank}.jsonl'
    with test_file.open('x') as f:
        for q,i in enumerate(chosen[rank::3]):
            r=rows[i];p=r['prompt_length']
            ids,teacher=forward(r['ids'],p)
            def test(k):
                pairs=[scores(model,ids,p,m,teacher) for m in masks[k]]
                return [torch.stack(z,dim=1).reshape(4,32,8).mean(1).double().mean(0).tolist() for z in zip(*pairs)]
            if q%128==0:
                prior=oldeval[i]
                require(prior['sample']==i,'K20 alignment')
                reference=np.array([prior[key] for key in ['kl','nll']]).mean(1)
                gap=float(np.abs(np.array(test(20))-reference).max())
                require(gap<1e-6,'eval replay')
                err.append(gap)
            f.write(json.dumps([i,{str(k):test(k) for k in NEW}],allow_nan=False)+'\n')
            if q%32==0:
                f.flush();print('EVAL',rank,q+1,round(time.monotonic()-t,1),flush=True)
    require(set(os.sched_getaffinity(0))==set(cpus),'affinity')
    write(out/f'worker_{rank}.json',dict(passed=True,train=sha256(train_file),evaluation=sha256(test_file),
          checks=len(err),max_error=max(err),seconds=time.monotonic()-t,gpu=torch.cuda.get_device_name(rank)))
def hashes():
    files=[Path(__file__),S19/'private_costs.json',S19/'protocol.json',S20/'protocol.json',S20/'static_controls.json',
           S53/'done.json',*BANKS.values(),*MODEL.glob('pytorch_model-*.bin')]
    h={str(f.relative_to(ROOT) if f.is_relative_to(ROOT) else f.name):sha256(f) for f in files}
    for f in MODEL.glob('pytorch_model-*.bin'):
        require(h[f.name]==PRO['source_sha256'][str(f)],'weights')
    return h
def main():
    out=Path(os.environ['NEUROBYPASS_RUN_DIR'])
    cpus=list(map(int,os.environ['NEUROBYPASS_CPU_IDS'].split(',')))
    require(len(cpus)==32 and os.environ['NEUROBYPASS_GPU_COUNT']=='3' and set(os.sched_getaffinity(0))==set(cpus),'resources')
    pin_threads(cpus[30:])
    d,ids=data();rows,chosen=prompts()
    masks=banks()
    initial=hashes()
    write(out/'protocol.json',dict(k=KS,seed=DRAWS,model='OPT-13B',new=NEW,per_length=REPS,n_train=len(ids),
        sample_hash=hashlib.sha256(np.asarray(chosen,dtype='<i4').tobytes()).hexdigest(),inputs=initial,
        scope='Historical Stage53 stratified subset. Reuse TRAIN256 for fixed800, only TRAIN used for default selection. No recovery tuning.'))
    torch.multiprocessing.spawn(worker,args=(out,),nprocs=3,join=True)
    require(initial==hashes(),'source drift')
    write(out/'done.json',dict(passed=True,preserved=True,workers=[read(out/f'worker_{i}.json') for i in range(3)]))
if __name__=='__main__':main()
