"""Stage41 seven-route train/cal labels; exact old-four score replay, no holdout.

New label/timing outputs only. Reuse verified full-prompt feature cache later.
The measured median3 is a training cost proxy, not deployed end-to-end speed.
"""
import os
for _n in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_n] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from full_context_experiment_v1 import (Workers, preserve, read_lines, resources,
    setup_worker, thread_record, verify_preserved, write)
from horizontal_quality_v3 import pin_threads
from prompt_permutation_core_v1 import score_fields
from route5_accuracy_labels_v2 import ROOT, primary_values, require, load, jsonl
from route5_certified_cache_v1 import cached_score
from route5_expanded_labels_v1 import prepared_inputs
from stage1_benchmark_v2 import sha256, stamp

TRAINING = ROOT/'runs/stage36_expansion_20261207_01_training'
REPEATS = 3
KS = [12, 14, 16, 18, 20, 22, 24]


def worker(rank, cfg, inbox, messages):
    setup_worker(rank)
    from transformers import AutoModelForCausalLM
    device = torch.device(f'cuda:{rank}')
    model = AutoModelForCausalLM.from_pretrained(cfg['model'], local_files_only=True,
        torch_dtype=torch.float16, attn_implementation='sdpa').to(device).eval().requires_grad_(False)
    require(len(model.model.decoder.layers) == 40 and model.config.hidden_size == 5120, 'Expected OPT13B')
    require(model.config._attn_implementation == 'sdpa', 'Expected SDPA')
    out = Path(cfg['output']); records = read_lines(out/'private_inputs.jsonl')[rank::4]
    routes = cfg['routes']; checks = []
    with torch.inference_mode():
        for route in routes:
            checks.append({'k': route['k'], **cached_score(model, records[0], route['skips'], device, check=True)})
    write(out/f'cache_checks_{rank:03d}.json', {'passed': True, 'checks': checks})
    messages.put({'kind': 'ready', 'rank': rank})
    require(inbox.get() == {'kind':'labels'}, 'Unexpected command')
    start = time.monotonic(); evaluations = 0
    with (out/f'private_labels_{rank:03d}.jsonl').open('x') as stream, torch.inference_mode():
        for offset, record in enumerate(records):
            scores, timings, peaks = {}, {i:[] for i in range(7)}, {}
            for repeat in range(REPEATS):
                order = np.random.default_rng(410579 + 31*record['input_index'] + repeat).permutation(7)
                for j in order.tolist():
                    torch.cuda.synchronize(device); tick = time.perf_counter()
                    observation = torch.tensor(record['route_ids'], dtype=torch.long, device=device)[None]
                    value = cached_score(model, record, routes[j]['skips'], device, check=False)
                    del observation
                    torch.cuda.synchronize(device); elapsed = time.perf_counter()-tick
                    require(math.isfinite(elapsed) and elapsed > 0, 'Invalid timing')
                    require(np.isfinite(value['scores']).all(), 'Invalid scores')
                    if j in scores:
                        require(np.allclose(scores[j], value['scores'], rtol=0, atol=1e-6), 'Repeated scores differ')
                    else:
                        scores[j] = value['scores']
                    timings[j].append(elapsed); peaks[j] = value['peak_kv_bytes']; evaluations += 1
            labels = []
            for j, route in enumerate(routes):
                primary = primary_values(record, scores[j]); check = score_fields(record, scores[j])
                require(primary['correct'] == check['correct' if record['task']=='winogrande' else 'correct_norm'], 'Metric mismatch')
                labels.append({'index':j, 'k':route['k'], 'skips':route['skips'], 'scores':scores[j],
                    **primary, 'time_seconds':float(np.median(timings[j])),
                    'time_repeats_seconds':timings[j], 'peak_kv_bytes':peaks[j]})
            row = {k:record[k] for k in ('global_id','input_index','task','sample','split',
                'document_sha256','content_sha256','router_input_sha256')}
            row.update({'rank':rank, 'source_split':'train', 'prompt_tokens':len(record['route_ids']),
                'target_tokens':sum(record['target_lengths']), 'options':len(record['sequence_ids']),
                'routes':labels, 'correct':[v['correct'] for v in labels],
                'cost_seconds':[v['time_seconds'] for v in labels]})
            stream.write(json.dumps(row, allow_nan=False)+'\n'); stream.flush()
            if offset%8 == 0 or offset+1 == len(records):
                messages.put({'kind':'progress','phase':'fine_labels','rank':rank,
                    'completed':offset+1,'total':len(records),'seconds':time.monotonic()-start})
    write(out/f'worker_receipt_{rank:03d}.json', {'rank':rank,'records':len(records),
        'evaluations':evaluations,'worker_seconds':time.monotonic()-start,
        'labels_sha256':sha256(out/f'private_labels_{rank:03d}.jsonl'),
        'peak_allocated_bytes':torch.cuda.max_memory_allocated(device), **thread_record()})
    messages.put({'kind':'done','rank':rank})
    require(inbox.get() is None, 'Unexpected second command')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared-run', required=True, type=Path)
    parser.add_argument('--bank-run', required=True, type=Path)
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--probe-run', type=Path)
    args = parser.parse_args()
    cpus = resources(); pin_threads(cpus[40:42]); torch.set_num_threads(2); torch.set_num_interop_threads(1)
    out = Path(os.environ['NEUROBYPASS_RUN_DIR'])
    names = ('route5_expanded_labels_v1.py','route5_accuracy_labels_v2.py','route5_certified_cache_v1.py',
        'budget_runtime_v3.py','evaluate_full_context_four_gpu_v1.py','full_context_core_v1.py',
        'full_context_experiment_v1.py','horizontal_data_v1.py','horizontal_quality_v3.py',
        'prompt_permutation_core_v1.py','prompt_fixed_core_v1.py','run_with_resources_v2.py')
    hashes = {str(p):sha256(p) for p in [Path(__file__)]+[ROOT/'tools'/n for n in names]}
    manifest, records = prepared_inputs(args.prepared_run, args.probe)
    paths = [args.bank_run/'bank.json', args.bank_run/'gpu_work_complete.json',
        args.prepared_run/'data_manifest.json', args.prepared_run/'private_traincal_inputs.jsonl',
        TRAINING/'private_train_n6144_labels.jsonl', TRAINING/'private_calibration_labels.jsonl',
        TRAINING/'n6144/protocol.json']
    inputs_hashes = {str(p):sha256(p) for p in paths}
    parent = load(TRAINING/'n6144/protocol.json')
    for p in paths[-3:-1]:
        require(inputs_hashes[str(p)] == parent['inputs_sha256'][str(p)], 'Old labels changed')
    bank = load(args.bank_run/'bank.json')
    require(bank['usable_for_main'] and not bank['probe'] and [r['k'] for r in bank['routes']]==KS, 'Invalid bank')
    require(load(args.bank_run/'gpu_work_complete.json')['bank_sha256']==sha256(args.bank_run/'bank.json'), 'Bank changed')
    oldbank = load(args.prepared_run/'bank.json')
    for old in oldbank['routes']:
        require(next(r for r in bank['routes'] if r['k']==old['k'])['skips']==old['skips'], 'Old mask changed')
    if not args.probe:
        require(args.probe_run is not None, 'Passed probe required')
        prior = load(args.probe_run/'protocol.json')
        require(prior['probe'] and prior['source_sha256']==hashes and prior['input_sha256']==inputs_hashes, 'Probe inputs/source differ')
        require(load(args.probe_run/'verification.json')['passed'] and load(args.probe_run/'status.json')['exit_code']==0, 'Probe failed')
    tracked = preserve(ROOT, out)
    cfg = {'stage':41,'output':str(out),'model':manifest['model'],'routes':bank['routes'],
        'probe':args.probe,'source_sha256':hashes,'input_sha256':inputs_hashes,
        'timing_repeats':REPEATS,'resources':'4 GPUs/42 CPUs: worker10/controller2',
        'cost_scope':'Resident full-MC cached likelihood median3 including observation H2D; excludes routing/setup. Training proxy, not end-to-end speed.',
        'holdout_parsed_or_scored':False, 'feature_policy':'Reuse Stage38 verified full-prompt pooled cache; do not extract duplicate embeddings.'}
    write(out/'protocol.json', cfg); write(out/'bank.json',bank); jsonl(out/'private_inputs.jsonl',records)
    oldrows = read_lines(paths[4])+read_lines(paths[5]); oldmap = {r['global_id']:r for r in oldrows}
    require(len(oldmap)==7680, 'Invalid old labels')
    with Workers(worker,cfg) as workers:
        workers.receive(4,'ready'); workers.send_all({'kind':'labels'}); workers.receive(4,'done')
    expected = {r['global_id']:r for r in records}; rows=[]; seen=set(); replay_error=0.
    for rank in range(4):
        receipt=load(out/f'worker_receipt_{rank:03d}.json'); path=out/f'private_labels_{rank:03d}.jsonl'
        require(sha256(path)==receipt['labels_sha256'],'Worker labels changed')
        local=read_lines(path)
        require(receipt['records']==len(local)==len(records[rank::4]) and receipt['evaluations']==len(local)*7*REPEATS,'Incomplete coverage')
        allowed=cpus[rank*10:(rank+1)*10]
        require(receipt['cpu_ids']==allowed and receipt['threads']==10,'Resource mismatch')
        require(all(set(v)<=set(allowed) for v in receipt['thread_cpu_ids'].values()),'Thread escaped affinity')
        for row in local:
            identity=row['global_id']; require(identity in expected and identity not in seen,'Unknown/duplicate ID'); seen.add(identity)
            record=expected[identity]; old=oldmap[identity]
            for key in ('input_index','split','task','sample','document_sha256','content_sha256','router_input_sha256'):
                require(row[key]==record[key],'Record provenance differs')
            require(row['input_index']%4==rank and row['rank']==rank,'Wrong partition')
            for key in ('split','task','sample','document_sha256','content_sha256','router_input_sha256'):
                require(row[key]==old[key],'Historical provenance differs')
            require(len(row['routes'])==7,'Missing route')
            for j,(label,route) in enumerate(zip(row['routes'],bank['routes'])):
                require(label['index']==j and label['k']==route['k'] and label['skips']==route['skips'],'Route changed')
                for key,value in primary_values(record,label['scores']).items(): require(label[key]==value,'CPU metric replay differs')
                times=label['time_repeats_seconds']
                require(len(times)==REPEATS and all(math.isfinite(t) and t>0 for t in times),'Invalid times')
                require(label['time_seconds']==float(np.median(times)),'Median mismatch')
                if route['k'] in (12,16,20,24):
                    previous=next(r for r in old['routes'] if r['k']==route['k'])
                    error=float(np.max(np.abs(np.array(label['scores'])-previous['scores'])))
                    replay_error=max(error,replay_error)
                    require(error<=1e-6 and label['correct']==previous['correct'],'Old-four score replay mismatch')
            require(row['correct']==[r['correct'] for r in row['routes']],'Correctness mismatch')
            require(row['cost_seconds']==[r['time_seconds'] for r in row['routes']],'Cost mismatch')
            rows.append(row)
    require(seen==set(expected),'Missing labels'); rows.sort(key=lambda r:r['input_index'])
    jsonl(out/'private_labels.jsonl',rows)
    summary={'records':len(rows),'counts':dict(Counter(r['split'] for r in rows)),
        'old_four_max_score_error':replay_error,'static':{}}
    for split in ('train','calibration'):
        part=[r for r in rows if r['split']==split]
        if part:
            summary['static'][split]=[{'k':k,'accuracy':float(np.mean([r['correct'][j] for r in part])),
                'mean_seconds':float(np.mean([r['cost_seconds'][j] for r in part]))} for j,k in enumerate(KS)]
    write(out/'summary.json',summary)
    for p,d in {**hashes,**inputs_hashes}.items(): require(sha256(p)==d,'Source/input changed')
    verify_preserved(out,tracked)
    write(out/'verification.json',{'passed':True,'records':len(rows),'old_four_max_score_error':replay_error,
        'labels_sha256':sha256(out/'private_labels.jsonl'),'holdout_parsed_or_scored':False,
        'cpu_score_replay_and_resources_verified':True,'preserved_files':len(tracked)})
    stamp('stage41_labels_complete',**summary)


if __name__=='__main__':
    main()
