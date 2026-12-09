"""Conditional Stage41 development timing: physical statics vs resident dynamics.

No policy fitting. Only prequalified policies from the frozen CPU experiment.
Includes full-prompt routing, compact dispatch, discarded cascade passes and
fresh cache reconstruction. Model/layout loading is reported separately.
"""
import os
for _n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_n]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import argparse
import gc
import json
from pathlib import Path
import time
import numpy as np
import torch
from budget_runtime_v3 import Runtime
from route5_certified_cache_v1 import cached_score
from route5_compact_resident_v1 import CompactResident
from route5_light_router_v1 import pool_embeddings
from full_context_core_v1 import prompt_embeddings
from full_context_experiment_v1 import (Workers, resources, setup_worker, thread_record,
    preserve, verify_preserved, write, read_lines)
from route5_accuracy_labels_v2 import primary_values, require, load, jsonl
from horizontal_quality_v3 import pin_threads
from stage1_benchmark_v2 import sha256, stamp

ROOT=Path(__file__).resolve().parents[1]


def candidates(summary):
    policies=[]
    for name,row in summary['arms'].items():
        if row['proceed_to_development_timing']:
            policies.append({'name':name,**row['policy']})
    # Pick first-pass K on TRAIN alone; calibration can veto, never rerank.
    seen=set()
    for name,ks in (('cascade_coarse',[16,20,24]),('cascade_fine',[14,16,18,20,22,24])):
        eligible=[r for r in summary['confidence_cascades'] if r['first_k'] in ks and r['train'] is not None]
        if not eligible: continue
        best=min(eligible,key=lambda r:(r['train']['cost_proxy_seconds'],r['first_k']))
        if best['first_k'] in seen or not best['proceed_to_development_timing']: continue
        seen.add(best['first_k'])
        policies.append({'name':name,'kind':'cascade','first_k':best['first_k'],
            'threshold':best['train']['threshold']})
    return policies


def worker(rank,cfg,inbox,messages):
    setup_worker(rank)
    from transformers import AutoModelForCausalLM
    out=Path(cfg['output']); records=read_lines(out/'private_inputs.jsonl')[rank::4]
    expected={r['global_id']:r for r in read_lines(out/'private_labels.jsonl')}
    frozen=load(cfg['saved_predictions'])
    expected_delta=dict(zip(frozen['calibration_ids'],frozen['calibration_delta']))
    model=AutoModelForCausalLM.from_pretrained(cfg['model'],local_files_only=True,
        torch_dtype=torch.float16,attn_implementation='sdpa').eval().requires_grad_(False)
    runtime=Runtime(model,f'cuda:{rank}'); device=runtime.device
    checkpoint=torch.load(cfg['checkpoint'],map_location='cpu',weights_only=True)
    require(checkpoint['pooling_source_sha256']==sha256(ROOT/'tools/route5_light_router_v1.py'),'Pool source differs')
    weight=checkpoint['weight'].to(device); bias=checkpoint['bias'].to(device)
    routes=cfg['routes']; work=torch.tensor([(40-r['k'])/28 for r in routes],device=device)
    messages.put({'kind':'ready','rank':rank})
    require(inbox.get()=={'kind':'run'},'Unexpected measurement command')
    trials=[]
    for repeat in range(3):
        shift=(rank+repeat)%len(cfg['policies']); policies=cfg['policies'][shift:]+cfg['policies'][:shift]
        for policy in policies:
            runtime.empty(); torch.cuda.synchronize(device); tick=time.perf_counter()
            physical=policy['kind']=='static'
            runtime.activate(routes[policy['index']]['skips'] if physical else [],physical)
            torch.cuda.synchronize(device); setup=time.perf_counter()-tick
            compact=None if physical else CompactResident(model,[r['skips'] for r in routes])
            def request(record):
                passes=1
                if physical:
                    j=policy['index']; result=cached_score(model,record,[],device)
                elif policy['kind']=='router':
                    ids=torch.tensor(record['route_ids'],dtype=torch.long,device=device)[None]
                    embed=prompt_embeddings(model,ids)[0]
                    logits=torch.nn.functional.linear(pool_embeddings(embed),weight,bias).reshape(6,3)
                    prob=logits.softmax(-1); delta=torch.cat((prob.new_zeros(1),prob[:,2]-prob[:,0]))
                    a=torch.tensor(policy['actions'],device=device)
                    j=int(a[(delta[a]-policy['lambda']*work[a]).argmax()])
                    del ids,embed,logits,prob,delta,a
                    with compact.route(j): result=cached_score(model,record,[],device)
                else:
                    j=next(i for i,r in enumerate(routes) if r['k']==policy['first_k'])
                    with compact.route(j): result=cached_score(model,record,[],device)
                    values=np.array(result['scores'],dtype=float)
                    if record['task']!='winogrande': values=values/np.array(record['normalization_lengths'])
                    values=np.sort(values)
                    if values[-1]-values[-2]<policy['threshold']:
                        j=0; passes=2
                        with compact.route(j): result=cached_score(model,record,[],device)
                torch.cuda.synchronize(device)
                return {'global_id':record['global_id'],'route_index':j,'k':routes[j]['k'],
                    'scores':result['scores'],'correct':primary_values(record,result['scores'])['correct'],
                    'passes':passes,'peak_kv_bytes':result['peak_kv_bytes']}
            with torch.inference_mode():
                for record in records[:3]: request(record)
                torch.cuda.synchronize(device); torch.cuda.reset_peak_memory_stats(device); started=time.perf_counter()
                requests=[request(record) for record in records]
                torch.cuda.synchronize(device); elapsed=time.perf_counter()-started
            for item in requests:
                reference=expected[item['global_id']]['routes'][item['route_index']]
                require(np.allclose(item['scores'],reference['scores'],atol=1e-6,rtol=0),'Timed route score replay failed')
                require(item['correct']==reference['correct'],'Timed correctness differs')
                if policy['kind']=='router':
                    a=np.array(policy['actions']); predicted=np.array(expected_delta[item['global_id']])
                    expected_index=int(a[(predicted[a]-policy['lambda']*np.array([(40-r['k'])/28 for r in routes])[a]).argmax()])
                    require(item['route_index']==expected_index,'CPU/GPU frozen policy decision differs')
                elif policy['kind']=='cascade':
                    first=next(i for i,r in enumerate(routes) if r['k']==policy['first_k'])
                    values=sorted(expected[item['global_id']]['routes'][first]['primary_scores'])
                    expected_index=0 if values[-1]-values[-2]<policy['threshold'] else first
                    require(item['route_index']==expected_index,'Frozen cascade decision differs')
            trial={'name':policy['name'],'kind':policy['kind'],'repeat':repeat,'rank':rank,
                'records':len(records),'dataset_seconds':elapsed,'gpu_layout_setup_seconds':setup,
                'accuracy':float(np.mean([r['correct'] for r in requests])),
                'mean_k':float(np.mean([r['k'] for r in requests])),
                'total_model_passes':sum(r['passes'] for r in requests),
                'peak_allocated_bytes':torch.cuda.max_memory_allocated(device),
                'peak_reserved_bytes':torch.cuda.max_memory_reserved(device),'requests':requests}
            write(out/f'private_trial_{rank}_{repeat}_{policy["name"]}.json',trial)
            trials.append({k:v for k,v in trial.items() if k!='requests'})
            del compact; gc.collect()
            messages.put({'kind':'progress','rank':rank,'phase':'fine_timing',
                'policy':policy['name'],'repeat':repeat,'seconds':elapsed})
    runtime.empty()
    write(out/f'worker_{rank}.json',{'passed':True,'trials':trials,**thread_record()})
    messages.put({'kind':'done','rank':rank})
    require(inbox.get() is None,'Unexpected second command')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--training-run',required=True,type=Path); ap.add_argument('--labels-run',required=True,type=Path)
    args=ap.parse_args(); cpus=resources(); pin_threads(cpus[40:42]); torch.set_num_threads(2); torch.set_num_interop_threads(1)
    out=Path(os.environ['NEUROBYPASS_RUN_DIR']); tracked=preserve(ROOT,out)
    require(load(args.training_run/'verification.json')['passed'],'Training unverified')
    summary=load(args.training_run/'summary.json'); dynamic=candidates(summary); require(dynamic,'No qualifying dynamic policy')
    checkpoint=args.training_run/'private_fine_router.pth'
    require(sha256(checkpoint)==summary['checkpoint_sha256'],'Checkpoint changed')
    bank=load(args.labels_run/'bank.json'); require(load(args.labels_run/'verification.json')['passed'],'Labels unverified')
    inputs=read_lines(args.labels_run/'private_inputs.jsonl'); inputs=[r for r in inputs if r['split']=='calibration']
    labels=read_lines(args.labels_run/'private_labels.jsonl'); labels=[r for r in labels if r['split']=='calibration']
    require(len(inputs)==len(labels)==1536 and [r['global_id'] for r in inputs]==[r['global_id'] for r in labels],'Calibration mismatch')
    order=np.random.default_rng(410587).permutation(len(inputs)); inputs=[inputs[i] for i in order]; labels=[labels[i] for i in order]
    jsonl(out/'private_inputs.jsonl',inputs); jsonl(out/'private_labels.jsonl',labels)
    policies=[{'name':f'static_K{r["k"]}','kind':'static','index':r['index']} for r in bank['routes']]+dynamic
    dependencies=[Path(__file__)]+[ROOT/'tools'/n for n in ('budget_runtime_v3.py','route5_certified_cache_v1.py',
        'route5_compact_resident_v1.py','route5_light_router_v1.py','full_context_core_v1.py',
        'full_context_experiment_v1.py','prompt_fixed_core_v1.py','selective_residency_core_v1.py')]
    hashes={str(p):sha256(p) for p in dependencies+[checkpoint,args.training_run/'summary.json',args.training_run/'private_predictions.json',args.labels_run/'bank.json',
        args.labels_run/'private_inputs.jsonl',args.labels_run/'private_labels.jsonl']}
    cfg={'output':str(out),'model':bank['model'],'routes':bank['routes'],'policies':policies,
        'checkpoint':str(checkpoint),'saved_predictions':str(args.training_run/'private_predictions.json'),
        'source_input_sha256':hashes,'holdout_parsed_or_scored':False,
        'scope':'Previously consumed calibration; four equal shards, each policy repeated3 on every shard. Report sum of shard times (serial-equivalent), not parallel wall throughput.',
        'timing':'Complete tokenized-request loop, including embedding/router/dispatch/retries/inputs/score. Layout/model loading separate. Dynamic resident weights, static physically compact.'}
    write(out/'protocol.json',cfg)
    with Workers(worker,cfg) as workers:
        workers.receive(4,'ready'); workers.send_all({'kind':'run'}); workers.receive(4,'done')
    trials=[]
    for rank in range(4):
        receipt=load(out/f'worker_{rank}.json'); allowed=cpus[10*rank:10*(rank+1)]
        require(receipt['passed'] and receipt['cpu_ids']==allowed and receipt['threads']==10,'Timing resource check failed')
        require(all(set(v)<=set(allowed) for v in receipt['thread_cpu_ids'].values()),'Thread affinity escaped')
        trials+=receipt['trials']
    result=[]
    for policy in policies:
        selected=[r for r in trials if r['name']==policy['name']]
        require(len(selected)==12 and all(r['records']==384 for r in selected),'Missing trials')
        totals=[sum(r['dataset_seconds'] for r in selected if r['repeat']==repeat) for repeat in range(3)]
        accuracies=[float(np.mean([r['accuracy'] for r in selected if r['repeat']==repeat])) for repeat in range(3)]
        require(max(accuracies)==min(accuracies),'Nondeterministic timed accuracy')
        result.append({'name':policy['name'],'kind':policy['kind'],'accuracy':accuracies[0],
            'serial_equivalent_seconds_median':float(np.median(totals)),'serial_equivalent_seconds_repeats':totals,
            'peak_allocated_bytes_max':max(r['peak_allocated_bytes'] for r in selected),
            'mean_k':float(np.mean([r['mean_k'] for r in selected])),
            'model_passes_per_repeat':sum(r['total_model_passes'] for r in selected)/3})
    baseline=next(r for r in result if r['name']=='static_K12')
    for r in result:
        r['time_saving_vs_physical_k12']=1-r['serial_equivalent_seconds_median']/baseline['serial_equivalent_seconds_median']
        r['delta_pp_vs_k12']=100*(r['accuracy']-baseline['accuracy'])
    for p,d in hashes.items(): require(sha256(p)==d,'Timing source/input changed')
    verify_preserved(out,tracked)
    write(out/'summary.json',{'passed':True,'policies':result,'scope':cfg['scope'],'timing':cfg['timing'],
        'holdout_parsed_or_scored':False})
    write(out/'verification.json',{'passed':True,'timed_scores_exactly_replayed':True,
        'heldout_parsed_or_scored':False,'source_and_inputs_preserved':True})
    stamp('stage41_timing_complete',policies=result)


if __name__=='__main__': main()
