"""Stage37: calibrate all Stage36 models, then freeze and evaluate new holdout.

Four GPU workers/42 CPUs. No fitting or architecture changes. Preparation uses
only train/calibration. Probe uses12training inputs. Main requires the same
frozen policies and source hashes as the passed probe before decoding holdout.
"""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch
from route5_accuracy_router_v2 import choose_policy, read_rows, sha256
from route5_light_router_v1 import load_router
from route5_light_pilot_v1 import (Runtime, calibrate, engineering, load,
    load_predictor, one_trial, require, score_router)
from route5_compact_resident_v1 import CompactResident
from full_context_experiment_v1 import (Workers, preserve, resources, setup_worker,
    thread_record, verify_preserved, write)
from horizontal_quality_v3 import pin_threads
from route5_scale_eval_summary_v1 import summarize

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / 'runs/stage36_expansion_20261207_01_training'
LABELS = ROOT / 'runs/stage36_expansion_20261207_01_labels_main'
DATA = ROOT / 'runs/stage36_expanded_data_20261207_01'
ARMS = ((1536, 'light_bce'), (1536, 'light_pairwise'),
        (6144, 'light_bce'), (6144, 'light_pairwise'))
ORDER_SEED = 370587
LATENCY_SEED = 370579


def jsonl(path, rows):
    with Path(path).open('x') as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + '\n')


def dependencies():
    names = ('route5_scale_eval_summary_v1.py', 'route5_light_pilot_v1.py',
        'route5_light_router_v1.py', 'route5_compact_resident_v1.py',
        'route5_accuracy_router_v2.py', 'route5_accuracy_runtime_v3.py',
        'route5_certified_cache_v1.py', 'budget_runtime_v3.py',
        'prompt_fixed_core_v1.py', 'selective_residency_core_v1.py',
        'full_context_core_v1.py', 'full_context_experiment_v1.py',
        'horizontal_quality_v3.py', 'prompt_permutation_core_v1.py', 'run_with_resources_v2.py')
    return [Path(__file__)] + [ROOT / 'tools' / n for n in names]


def training_contract():
    require(load(TRAINING / 'verification.json')['passed'], 'Training verification missing')
    summary = load(TRAINING / 'summary.json')
    require(summary['passed'] and not summary['new_holdout_parsed_or_scored'], 'Unexpected training scope')
    require(load(LABELS / 'verification.json')['passed'], 'Labels not verified')
    require(load(LABELS / 'status.json')['exit_code'] == 0, 'Labels run failed')
    parent = load(TRAINING / 'protocol.json')
    for path, digest in parent['source_sha256'].items():
        require(sha256(path) == digest, 'Parent training source changed')
    label_manifest = load(LABELS / 'labels_manifest.json')
    require(sha256(LABELS / 'labels_manifest.json') == parent['labels_manifest_sha256'], 'Label manifest changed')
    require(sha256(label_manifest['consolidated_labels_path']) == parent['labels_sha256'], 'Parent labels changed')
    records = []
    for rank, (size, arm) in enumerate(ARMS):
        result, = [r for r in summary['results'] if r['train_records'] == size]
        require(sha256(result['summary_path']) == result['summary_sha256'], 'Training receipt changed')
        source, = [r for r in result['arms'] if r['arm'] == arm]
        require(sha256(source['checkpoint']) == source['checkpoint_sha256'], 'Checkpoint changed')
        protocol = load(TRAINING / f'n{size}/protocol.json')
        for path, digest in protocol['inputs_sha256'].items():
            require(sha256(path) == digest, 'Training labels changed')
        require(sha256(ROOT / 'tools/route5_light_router_v1.py') == protocol['source_sha256'], 'Trainer source changed')
        profile_path = TRAINING / f'train_n{size}_cost_profile.json'
        train_path = TRAINING / f'private_train_n{size}_labels.jsonl'
        train_ids = {r['global_id'] for r in read_rows(train_path)}
        profile = load(profile_path)
        require(len(train_ids) == size and set(profile['training_ids']) == train_ids, 'Cost fitting split mismatch')
        records.append({'rank': rank, 'train_records': size, 'base_arm': arm,
            'arm': f'n{size}_{arm}', 'checkpoint': source['checkpoint'],
            'checkpoint_sha256': source['checkpoint_sha256'],
            'saved_predictions_path': str(TRAINING / f'n{size}/private_{arm}_predictions.json'),
            'saved_predictions_sha256': sha256(TRAINING / f'n{size}/private_{arm}_predictions.json'),
            'cost_profile_path': str(profile_path), 'cost_profile_sha256': sha256(profile_path)})
    return records


def static_policies(routes):
    return [{'policy_id': f'static_K{r["k"]}', 'arm': 'physical_static', 'kind': 'static',
        'static_route_index': r['index'], 'reference_route_index': r['index'],
        'reference_k': r['k'], 'tolerance': 0., 'dispatch': 'physical', 'train_records': None}
        for r in routes]


def worker(rank, cfg, inbox, messages):
    setup_worker(rank)
    from transformers import AutoModelForCausalLM
    out = Path(cfg['out'])
    model = AutoModelForCausalLM.from_pretrained(cfg['model'], local_files_only=True,
        torch_dtype=torch.float16, attn_implementation='sdpa').eval().requires_grad_(False)
    runtime = Runtime(model, f'cuda:{rank}')
    device = runtime.device; routes = cfg['routes']
    if cfg['phase'] == 'prepare':
        entry = cfg['entries'][rank]
        latency_inputs = read_rows(out / 'private_latency_inputs.jsonl')
        checks = engineering(runtime, routes, latency_inputs[0])
        write(out / f'engineering_{rank}.json', {'passed': True, 'checks': checks})
        runtime.activate([], False)
        compact = CompactResident(model, [r['skips'] for r in routes])
        router = load_router(entry['checkpoint'], device)
        profile = load(entry['cost_profile_path'])
        messages.put({'kind': 'ready', 'rank': rank})
        require(inbox.get() == {'kind': 'run'}, 'Wrong calibration barrier')
        with torch.inference_mode():
            for record in latency_inputs[:4]:
                score_router(model, router, 'light', record, device)
            values = []
            dummy = {'kind': 'router', 'lambda': .1, 'reference_cost_seconds': .12,
                'cost_profile': profile, '_cost_profile': profile}
            for repeat in range(3):
                for record in latency_inputs:
                    torch.cuda.synchronize(device); tick = time.perf_counter()
                    score = score_router(model, router, 'light', record, device)
                    index = choose_policy(dummy, score, len(record['route_ids']))
                    with compact.route(index):
                        pass
                    torch.cuda.synchronize(device); values.append(time.perf_counter() - tick)
            records = read_rows(out / 'private_calibration_inputs.jsonl')
            scores = np.asarray([score_router(model, router, 'light', r, device) for r in records])
        labels = read_rows(out / 'private_calibration_labels.jsonl')
        require([r['global_id'] for r in labels] == [r['global_id'] for r in records], 'Calibration ordering mismatch')
        require(sha256(entry['saved_predictions_path']) == entry['saved_predictions_sha256'], 'Saved predictions changed')
        saved = load(entry['saved_predictions_path'])
        require(saved['calibration_ids'] == [r['global_id'] for r in records], 'Saved calibration ordering mismatch')
        numerical_error = float(np.max(np.abs(scores - np.asarray(saved['calibration_scores']))))
        require(numerical_error <= 5e-4, 'CPU/GPU calibration prediction drift')
        policies = calibrate(entry['arm'], scores, labels, routes, profile,
            entry['checkpoint'], float(np.mean(values)))
        for policy in policies:
            policy['train_records'] = entry['train_records']
            policy['base_arm'] = entry['base_arm']
            policy['assigned_rank'] = rank
        write(out / f'private_calibration_predictions_{rank}.json', {
            'ids': [r['global_id'] for r in records], 'scores': scores.tolist()})
        write(out / f'prepared_{rank}.json', {'passed': True, **entry, 'policies': policies,
            'cpu_gpu_prediction_max_error': numerical_error,
            'latency': {'mean_seconds': float(np.mean(values)), 'median_seconds': float(np.median(values)),
                'p95_seconds': float(np.quantile(values, .95)), 'samples': len(values),
                'includes': 'Full prompt tensor/embedding, light router, CPU scores, decision, compact enter/exit',
                'inputs': [r['global_id'] for r in latency_inputs]}, **thread_record()})
        del compact, router; gc.collect(); runtime.empty()
    else:
        frozen = load(out / 'frozen_policies.json')
        wanted = set(cfg['policies_by_rank'][str(rank)])
        policies = [p for p in frozen['policies'] if p['policy_id'] in wanted]
        require(len(policies) == 6, 'Expected two operating points and four statics')
        records = read_rows(out / 'private_ordered_inputs.jsonl')
        if cfg['probe']:
            checks = engineering(runtime, routes, records[0])
            write(out / f'engineering_{rank}.json', {'passed': True, 'checks': checks})
        runtime.activate([], False)
        expected = {}
        with torch.inference_mode():
            for policy in policies:
                if policy['kind'] == 'static':
                    actions = [policy['static_route_index']] * len(records)
                else:
                    router = load_predictor(policy, device)
                    actions = [choose_policy({**policy, '_cost_profile': policy['cost_profile']},
                        score_router(model, router, 'light', r, device), len(r['route_ids'])) for r in records]
                    del router
                expected[policy['policy_id']] = dict(zip([r['global_id'] for r in records], actions))
        write(out / f'private_expected_routes_{rank}.json', expected)
        messages.put({'kind': 'ready', 'rank': rank})
        require(inbox.get() == {'kind': 'run'}, 'Wrong evaluation barrier')
        probe_labels = ({r['global_id']: r for r in read_rows(out / 'private_probe_labels.jsonl')}
                        if cfg['probe'] else None)
        with (out / f'private_trials_{rank}.jsonl').open('x') as stream:
            for repeat in range(cfg['repeats']):
                shift = (rank + repeat) % len(policies)
                for policy in policies[shift:] + policies[:shift]:
                    started = time.time()
                    trial = one_trial(runtime, policy, routes, records, repeat, rank)
                    trial['started_unix'] = started; trial['finished_unix'] = time.time()
                    for request in trial['requests']:
                        require(request['route_index'] == expected[policy['policy_id']][request['global_id']], 'Decision replay mismatch')
                        if probe_labels is not None:
                            label = probe_labels[request['global_id']]['routes'][request['route_index']]
                            require(np.allclose(request['scores'], label['scores'], rtol=0, atol=1e-6), 'Probe score drift')
                            require(request['correct'] == label['correct'], 'Probe correctness drift')
                    stream.write(json.dumps(trial, allow_nan=False) + '\n'); stream.flush()
                    messages.put({'kind': 'progress', 'rank': rank, 'phase': 'stage37_eval',
                        **{k: trial[k] for k in ('policy_id', 'repeat', 'accuracy', 'dataset_seconds', 'mean_k')}})
        runtime.empty()
        write(out / f'worker_{rank}.json', {'passed': True, 'rank': rank, **thread_record(),
            'trial_sha256': sha256(out / f'private_trials_{rank}.jsonl'),
            'expected_routes_sha256': sha256(out / f'private_expected_routes_{rank}.json')})
    messages.put({'kind': 'done', 'rank': rank})
    require(inbox.get() is None, 'Unexpected second command')


def prepare(out, cfg):
    entries = training_contract()
    manifest = load(DATA / 'data_manifest.json')
    require(manifest['passed'] and load(DATA / 'verification.json')['passed'], 'Data preparation failed')
    inputs_path = DATA / 'private_traincal_inputs.jsonl'
    require(sha256(inputs_path) == manifest['artifact_sha256'][inputs_path.name], 'Prepared inputs changed')
    all_inputs = read_rows(inputs_path)
    require(Counter(r['split'] for r in all_inputs) == {'train': 6144, 'calibration': 1536}, 'Wrong training inputs')
    by_id = {r['global_id']: r for r in all_inputs}
    small = read_rows(TRAINING / 'private_train_n1536_labels.jsonl')
    calibration = read_rows(TRAINING / 'private_calibration_labels.jsonl')
    require(len(calibration) == 1536 and all(r['split'] == 'calibration' for r in calibration), 'Wrong calibration labels')
    latency = []
    for i, task in enumerate(('piqa', 'hellaswag', 'winogrande')):
        group = [r for r in small if r['task'] == task]
        chosen = np.random.default_rng(LATENCY_SEED + i).permutation(len(group))[:16]
        latency.extend(by_id[group[j]['global_id']] for j in chosen)
    jsonl(out / 'private_latency_inputs.jsonl', latency)
    jsonl(out / 'private_calibration_inputs.jsonl', [by_id[r['global_id']] for r in calibration])
    jsonl(out / 'private_calibration_labels.jsonl', calibration)
    cfg.update({'entries': entries, 'calibration_records': 1536, 'new_holdout_parsed_or_scored': False,
        'input_sha256': {str(p): sha256(p) for p in (inputs_path, TRAINING / 'private_calibration_labels.jsonl',
            TRAINING / 'private_train_n1536_labels.jsonl', TRAINING / 'summary.json')}})
    write(out / 'protocol.json', cfg)
    with Workers(worker, cfg) as workers:
        workers.receive(4, 'ready'); workers.send_all({'kind': 'run'}); workers.receive(4, 'done')
    policies, latencies = [], {}
    for rank in range(4):
        result = load(out / f'prepared_{rank}.json')
        require(result['passed'] and len(result['policies']) == 2, 'Incomplete calibration')
        require(result['cpu_ids'] == resources()[10*rank:10*(rank+1)] and result['threads'] == 10, 'Worker CPU mismatch')
        policies += result['policies']; latencies[result['arm']] = result['latency']
    policies += static_policies(cfg['routes'])
    require(len(policies) == len({p['policy_id'] for p in policies}) == 12, 'Incomplete frozen policy bank')
    for path, digest in cfg['input_sha256'].items():
        require(sha256(path) == digest, 'Calibration input changed')
    write(out / 'frozen_policies.json', {'routes': cfg['routes'], 'policies': policies,
        'calibration_records': 1536, 'new_holdout_parsed_or_scored': False,
        'frozen_unix': time.time(), 'contract': 'All four Stage36 models and both reference operating points retained; no holdout selection.'})
    write(out / 'routing_latency.json', latencies)
    write(out / 'freeze_receipt.json', {'passed': True, 'policies_sha256': sha256(out / 'frozen_policies.json'),
        'source_sha256': cfg['source_sha256'], 'new_holdout_parsed_or_scored': False})
    print(json.dumps({'event': 'stage37_policies_frozen', 'policies': [
        {'id': p['policy_id'], 'kind': p['kind'], 'accuracy': p.get('calibration', {}).get('accuracy')}
        for p in policies if p['arm'] != 'physical_static']}), flush=True)


def evaluate(out, cfg, args):
    source = args.frozen_run
    require(source is not None and load(source / 'verification.json')['passed'], 'Verified preparation required')
    receipt = load(source / 'freeze_receipt.json')
    require(receipt['passed'] and receipt['source_sha256'] == cfg['source_sha256'], 'Frozen source mismatch')
    source_path = source / 'frozen_policies.json'
    require(sha256(source_path) == receipt['policies_sha256'], 'Frozen policies changed')
    frozen = load(source_path)
    require(frozen['routes'] == cfg['routes'], 'Frozen candidate bank mismatch')
    for policy in frozen['policies']:
        if policy.get('checkpoint'):
            require(sha256(policy['checkpoint']) == policy['checkpoint_sha256'], 'Checkpoint changed')
    write(out / 'frozen_policies.json', frozen)
    cfg.update({'frozen_policy_sha256': sha256(out / 'frozen_policies.json'),
        'source_policy_sha256': sha256(source_path), 'probe': args.probe,
        'partition': 'train' if args.probe else 'holdout', 'repeats': 1 if args.probe else 3,
        'expected_records': 12 if args.probe else 1536,
        'policies_by_rank': {str(rank): [p['policy_id'] for p in frozen['policies']
            if p['arm'] in (f'n{size}_{arm}', 'physical_static')]
            for rank, (size, arm) in enumerate(ARMS)}})
    write(out / 'evaluation_commitment.json', {**cfg, 'committed_before_holdout_decode_unix': time.time(),
        'primary_rule': 'Lower sameGPU dataset mean wall time and accuracy loss<=1pp; point estimate, uncertainty reported.'})
    if not args.probe:
        require(args.probe_run is not None, 'Main requires probe')
        require(load(args.probe_run / 'verification.json')['passed'], 'Probe failed')
        require(load(args.probe_run / 'status.json')['exit_code'] == 0, 'Probe incomplete')
        probe = load(args.probe_run / 'protocol.json')
        require(probe['probe'] is True and probe['expected_records'] == 12 and probe['partition'] == 'train', 'Wrong engineering probe scope')
        require(probe['source_sha256'] == cfg['source_sha256'], 'Sources changed after probe')
        require(probe['source_policy_sha256'] == cfg['source_policy_sha256'], 'Policies changed after probe')
    manifest = load(DATA / 'data_manifest.json')
    if args.probe:
        path = DATA / 'private_train_inputs.jsonl'
        require(sha256(path) == manifest['artifact_sha256'][path.name], 'Prepared training inputs changed')
        train = read_rows(path)
        records = [r for task in ('piqa', 'hellaswag', 'winogrande')
            for r in [v for v in train if v['task'] == task][:4]]
        all_labels = read_rows(TRAINING / 'private_train_n6144_labels.jsonl')
        ids = {r['global_id'] for r in records}
        jsonl(out / 'private_probe_labels.jsonl', [r for r in all_labels if r['global_id'] in ids])
    else:
        path = DATA / 'private_holdout_inputs.jsonl'
        require(sha256(path) == manifest['artifact_sha256'][path.name], 'Prepared holdout changed')
        records = read_rows(path)
        traincal = read_rows(DATA / 'private_traincal_inputs.jsonl')
        for field in ('global_id', 'router_input_sha256', 'content_sha256'):
            require(not {r[field] for r in records} & {r[field] for r in traincal}, 'Data overlap: ' + field)
    require(len(records) == cfg['expected_records'] and all(r['split'] == cfg['partition'] for r in records), 'Wrong evaluation inputs')
    require(len({r['global_id'] for r in records}) == len(records), 'Duplicate evaluation IDs')
    records = [records[i] for i in np.random.default_rng(ORDER_SEED).permutation(len(records))]
    jsonl(out / 'private_ordered_inputs.jsonl', records)
    cfg['input_sha256'] = sha256(out / 'private_ordered_inputs.jsonl')
    write(out / 'protocol.json', cfg)
    with Workers(worker, cfg) as workers:
        workers.receive(4, 'ready'); workers.send_all({'kind': 'run'}); workers.receive(4, 'done')
    require(sha256(out / 'frozen_policies.json') == cfg['frozen_policy_sha256'], 'Frozen copy changed')
    for rank in range(4):
        record = load(out / f'worker_{rank}.json')
        require(record['cpu_ids'] == resources()[rank*10:(rank+1)*10] and record['threads'] == 10, 'Resource receipt mismatch')
    summarize(out, None if args.probe else ROOT / 'analysis' / f'{out.name}_results.zh-CN.md')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('prepare', 'evaluate'), required=True)
    parser.add_argument('--frozen-run', type=Path)
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--probe-run', type=Path)
    args = parser.parse_args()
    require(not (args.phase == 'prepare' and args.probe), 'Preparation always uses full calibration')
    cpus = resources(); pin_threads(cpus[40:42])
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    out = Path(os.environ['NEUROBYPASS_RUN_DIR'])
    tracked = preserve(ROOT, out)
    bank_path = DATA / 'bank.json'; bank = load(bank_path)
    require(sha256(bank_path) == load(DATA / 'data_manifest.json')['artifact_sha256']['bank.json'], 'Bank changed')
    require([r['k'] for r in bank['routes']] == [12, 16, 20, 24], 'Wrong candidate bank')
    cfg = {'phase': args.phase, 'out': str(out), 'model': bank['model'], 'routes': bank['routes'],
        'bank_sha256': sha256(bank_path), 'source_sha256': {str(p): sha256(p) for p in dependencies()},
        'gpu_count': 4, 'cpu_count': 42, 'order_seed': ORDER_SEED,
        'timing': 'MC dataset walltime includes full prompt embedding/router/compact dispatch and scoring; setup/tokenization/warmup separate; resident dynamic weights.',
        'holdout_scope': 'Stage36 new train-source holdout excluded from prior Stage33 inputs and official validation text; not a new public task benchmark.',
        'started_unix': time.time()}
    try:
        prepare(out, cfg) if args.phase == 'prepare' else evaluate(out, cfg, args)
        for path, digest in cfg['source_sha256'].items():
            require(sha256(path) == digest, 'Source changed: ' + path)
        verify_preserved(out, tracked)
        write(out / 'verification.json', {'passed': True, 'phase': args.phase,
            'probe': args.probe, 'preserved_files': len(tracked), 'completed_unix': time.time()})
        print(json.dumps({'event': 'stage37_complete', 'phase': args.phase, 'probe': args.probe, 'out': str(out)}), flush=True)
    except BaseException:
        write(out / 'failure.json', {'traceback': traceback.format_exc(), 'unix': time.time()})
        raise


if __name__ == '__main__':
    main()
