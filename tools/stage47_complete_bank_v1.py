"""Stage47. Complete the Stage29 K20 bank matrix without retraining or changing paths."""
import os
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var] = '1'
import argparse
import json
import math
import time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from full_context_experiment_v1 import write
from horizontal_quality_v3 import pin_threads
from stage1_benchmark_v2 import sha256
from evaluate_full_context_four_gpu_v1 import logs
from prompt_permutation_core_v1 import score_fields, metric_value
from adaptive_choice_core_v3 import load_choice
from full_context_core_v1 import prompt_embeddings

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT/'runs/stage29_literature_20261113_01_main'
TRAIN = ROOT/'runs/stage19_parallel_20261112_03_codebook'
REF = ROOT/'runs/stage20_codebook_refine_20261112_02_main'
BANK = TRAIN/'k20_b08_bank.json'
HIST = OLD/'private_quality_002.jsonl'
INPUT = OLD/'private_inputs.jsonl'
SEEDS = [579,580,581]
DYN = 'codebook8_train256_prompt'
STATIC = 'static_refined_bank_train800'
WIKI = 'wikitext_conditional'
TASKS = ['hellaswag','piqa','winogrande',WIKI]
read = lambda path: json.loads(Path(path).read_text())

def require(test, error):
    if not test:
        raise ValueError(error)

def sources():
    cfg = read(OLD/'protocol.json')
    bank = read(BANK)
    files = [Path(__file__), ROOT/'tools/stage47_bank_stats_v1.py',
             ROOT/'tools/prompt_permutation_core_v1.py', ROOT/'tools/deep_swap_core_v1.py',
             OLD/'protocol.json', OLD/'summary.json', OLD/'evidence_hashes.json',
             OLD/'data_manifest.json', OLD/'verification.json', HIST, INPUT, BANK,
             REF/'static_controls.json', TRAIN/'protocol.json', Path(cfg['model'])/'config.json',
             Path(cfg['model'])/'pytorch_model.bin.index.json']
    require(read(OLD/'verification.json')['passed'] and not cfg['probe'], 'source incomplete')
    for f, digest in cfg['source_sha256'].items():
        require(sha256(f)==digest, f)
        files.append(Path(f))
    for f in [HIST,INPUT]:
        require(sha256(f)==read(OLD/'evidence_hashes.json')[f.name]['sha256'], str(f))
    require(sha256(BANK)==cfg['bank_sha256'] and bank['train_best_index']==0
            and bank['training_documents']==256 and len(bank['routes'])==8, 'bank')
    require(read(REF/'static_controls.json')['best_route']==1 and
            read(REF/'candidate_bank.json')==bank,'800 control')
    files.append(REF/'candidate_bank.json')
    frozen = {r['seed']:r for r in cfg['policies'] if r['name']==DYN}
    require(sorted(frozen)==SEEDS,'router seeds')
    for seed in SEEDS:
        pair = []
        for arm in ['constant','prompt']:
            f = TRAIN/f'k20_b08_{arm}_s{seed}_fit.json'
            fit = read(f)
            pair.append((fit['initial_sha256'],fit['updates']))
            ck = fit['best']
            files.extend([f,Path(ck['path'])])
            require(sha256(ck['path'])==ck['sha256'],'checkpoint')
            obj = torch.load(ck['path'], map_location='cpu',weights_only=True)
            require(obj['seed']==seed and obj['bank_sha256']==cfg['bank_sha256'] and
                    obj['observe']==(arm=='prompt'), 'checkpoint config')
            if arm=='constant':
                state=obj['state_dict']
                require(obj['epoch']==0 and (state['prior'][1:]>0).all() and
                        all(torch.count_nonzero(state['head.1.'+p])==0 for p in ('weight','bias')),
                        'constant must equal route 0')
            else:
                require(ck==frozen[seed]['checkpoint'] and frozen[seed]['bank']==bank, 'router drift')
        require(pair[0]==pair[1], 'unpaired arms')
    return {str(p):sha256(p) for p in files}

def matrix():
    masks = [tuple(sorted(r['skips'])) for r in read(BANK)['routes']]
    require(len(set(masks))==8 and all(len(set(m))==len(m)==20 and min(m)>=2 and max(m)<40 for m in masks),'illegal path')
    records = [json.loads(s) for s in INPUT.open()]
    positions = {(r['task'],r['sample']):i for i,r in enumerate(records)}
    require(len(positions)==len(records)==13893 and
            Counter(r['task'] for r in records)==read(OLD/'data_manifest.json')['task_records'],'population')
    known = [{} for _ in records]
    choices = np.full((len(records),3),-1,dtype=int)
    controls = set()
    for line in HIST.open():
        row=json.loads(line)
        key=tuple(row['skips'])
        if key not in masks:
            continue
        i=positions[row['task'],row['sample']]
        r=records[i]
        a=masks.index(key)
        scores=row['scores']
        require(row['document_sha256']==r['document_sha256'] and row['router_tokens']==len(r['route_ids'])
                and row['k']==20 and len(scores)==len(r['sequence_ids'])
                and math.isfinite(sum(scores)) and metric_value(row)==metric_value(dict(task=r['task'],**score_fields(r,scores))),
                'invalid saved score')
        require(known[i].setdefault(a,scores)==scores,'nonidentical reuse')
        if row['policy']==DYN:
            j=SEEDS.index(row['seed'])
            require(choices[i,j]==-1,'duplicate router')
            choices[i,j]=a
        if row['policy']==STATIC:
            require(a==1 and i not in controls,'800 control drift')
            controls.add(i)
    require(choices.min()>=0 and len(controls)==len(records),'incomplete historical data')
    return records,masks,known,choices

def partitions(records):
    rng=np.random.default_rng(470579)
    pilot=[]
    for task in TASKS:
        ids=[i for i,r in enumerate(records) if r['task']==task]
        if task==WIKI:
            by_article={}
            for i in ids:
                by_article.setdefault(records[i]['document'],[]).append(i)
            take=rng.choice(list(by_article),32,replace=False)
            pilot.extend(i for doc in take for i in by_article[doc])
        else:
            pilot.extend(rng.choice(ids,128,replace=False).tolist())
    return sorted(pilot)

def work(records,known):
    pilot=partitions(records)
    subset=set(pilot)
    rest=[i for i in range(len(records)) if i not in subset]
    return {'pilot':[(i,a) for i in pilot for a in range(8) if a not in known[i]],
            'fixed':[(i,0) for i in rest if 0 not in known[i]],
            'complete':[(i,a) for i in rest for a in range(1,8) if a not in known[i]]}


def worker(rank, out, phases):
    from transformers import AutoModelForCausalLM
    cpus=list(map(int,os.environ['NEUROBYPASS_CPU_IDS'].split(',')))[rank*10:(rank+1)*10]
    pin_threads(cpus)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(rank)
    device=f'cuda:{rank}'
    cfg=read(OLD/'protocol.json')
    records,masks,known,choices=matrix()
    jobs=work(records,known)
    model=AutoModelForCausalLM.from_pretrained(cfg['model'],local_files_only=True,
        torch_dtype=torch.float16,attn_implementation='sdpa').eval().requires_grad_(False).to(device)
    require(len(model.model.decoder.layers)==40,'wrong model')
    routers=[load_choice(read(TRAIN/f'k20_b08_prompt_s{s}_fit.json')['best']['path'],device) for s in SEEDS]
    def compute(i,a):
        r=records[i]
        scores=[logs(model,ids,n,masks[a])[1] for ids,n in zip(r['sequence_ids'],r['target_lengths'])]
        require(math.isfinite(sum(scores)), 'nonfinite')
        return scores
    checks=0
    with torch.inference_mode():
        for task in TASKS:
            ids=[i for i in partitions(records) if records[i]['task']==task][rank::3]
            for i in (ids[0],ids[-1]):
                emb=prompt_embeddings(model,torch.tensor([records[i]['route_ids']],device=device))
                require([int(router(emb).argmin()) for router in routers]==choices[i].tolist(),'router replay')
                for a,saved in known[i].items():
                    require(compute(i,a)==saved,'score replay')
                    checks+=1
        write(out/f'replay_{rank}.json',{'score_cells':checks,'router_predictions':24,'cpu_ids':cpus,
              'torch':str(torch.__version__),'gpu':torch.cuda.get_device_name(rank)})
        print('replay ok',rank,checks,flush=True)
        for name in phases:
            path=out/f'private_{name}_{rank}.jsonl'
            todo=jobs[name][rank::3]
            start=time.monotonic()
            with path.open('x') as stream:
                for n,(i,a) in enumerate(todo,1):
                    stream.write(json.dumps([i,a,compute(i,a)])+'\n')
                    if n%128==0 or n==len(todo):
                        stream.flush()
                        print(name,rank,n,len(todo),round(time.monotonic()-start,2),flush=True)
            write(out/f'{name}_{rank}.json',{'count':len(todo),'sha256':sha256(path)})
    torch.cuda.synchronize()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--probe',action='store_true')
    args=p.parse_args()
    out=Path(os.environ['NEUROBYPASS_RUN_DIR'])
    require(len(os.sched_getaffinity(0))==32 and os.environ['NEUROBYPASS_GPU_COUNT']=='3','3 GPUs / 32 cores')
    hashes=sources()
    records,masks,known,choices=matrix()
    jobs=work(records,known)
    phases=[] if args.probe else list(jobs)
    protocol={'stage':47,'probe':args.probe,'model':read(OLD/'protocol.json')['model'],
              'seeds':SEEDS,'tasks':TASKS,'source_sha256':hashes,
              'reused_cells':sum(map(len,known)),'records':len(records),
              'new_cells':{k:len(v) for k,v in jobs.items()},'phases':phases,
              'pilot_seed':470579,'pilot_records':len(partitions(records)),
              'controls':'index 0 TRAIN256 equals all constant checkpoints; index 1 TRAIN800',
              'primary':'Macro mean over three MC tasks of dynamic minus expected within-task shuffled accuracy. Secondary paired per-task CIs and static controls. No checkpoint tuning.',
              'scope':'Historical Stage29 development populations. Conditional Wiki NLL. No timing claims.'}
    write(out/'protocol.json',protocol)
    print('historical rows checked',protocol['new_cells'],flush=True)
    torch.multiprocessing.spawn(worker,args=(out,phases),nprocs=3,join=True)
    require(all(sha256(p)==h for p,h in hashes.items()),'input drift')
    write(out/'done.json',{'source_hashes_preserved':True,'phases':phases,
            'score_replays':sum(read(out/f'replay_{i}.json')['score_cells'] for i in range(3))})
if __name__=='__main__':
    main()
