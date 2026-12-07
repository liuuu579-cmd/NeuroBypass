"""Stage35: unchanged Stage34 policies on the reused Stage33 holdout.

No fitting, recalibration, threshold selection or checkpoint selection occurs.
All four light operating points and four physical-static baselines are reported.
Two GPU workers share a21CPU reservation, with same-GPU static comparisons.
"""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import queue
import time
import traceback

import numpy as np
import torch
from route5_accuracy_router_v2 import choose_policy, read_rows, sha256
from route5_light_pilot_v1 import (LABELS, ROOT, Runtime, engineering, load,
    load_predictor, one_trial, pin, require, score_router)
from full_context_experiment_v1 import preserve, verify_preserved, write
from route5_frozen_holdout_summary_v1 import summarize

SOURCE = ROOT/'runs/stage34_light_router_20261123_01'
ORDER_SEED = 330587


def partition(path, split):
    result = []
    with Path(path).open() as stream:
        for line in stream:
            if f'"split": "{split}"' not in line:
                continue
            row = json.loads(line)
            require(row['split'] == split, 'Ambiguous partition field')
            result.append(row)
    return result


def dependencies():
    paths = [Path(__file__)]
    for name in ('route5_frozen_holdout_summary_v1.py', 'route5_light_pilot_v1.py',
            'route5_light_router_v1.py', 'route5_compact_resident_v1.py',
            'route5_accuracy_router_v2.py', 'route5_accuracy_runtime_v3.py',
            'route5_certified_cache_v1.py', 'budget_runtime_v3.py',
            'prompt_fixed_core_v1.py', 'selective_residency_core_v1.py',
            'full_context_core_v1.py', 'full_context_experiment_v1.py', 'run_with_resources_v2.py'):
        paths.append(ROOT/'tools'/name)
    return paths


def freeze(out):
    require(load(SOURCE/'verification.json')['passed'], 'Stage34 not verified')
    require(load(SOURCE/'status.json')['state'] == 'completed', 'Stage34 not complete')
    require(load(SOURCE/'light/training_summary.json')['passed'], 'Light training not complete')
    old = load(SOURCE/'protocol.json')
    for path, digest in old['source_sha256'].items():
        require(sha256(path) == digest, f'Stage34 source changed: {path}')
    original_path = SOURCE/'frozen_policies.json'
    original = load(original_path)
    require(sha256(original_path) == load(SOURCE/'calibration_runtime/summary.json')['policies_sha256'],
        'Stage34 policy receipt mismatch')
    frozen = {'source': str(original_path), 'source_sha256': sha256(original_path),
        'routes': original['routes'], 'policies': [], 'copied_unix': time.time(),
        'contract': 'Exact Stage34 policies. No fitting or recalibration on Stage33 holdout.'}
    for policy in original['policies']:
        if policy.get('predictor') == 'light' or policy['arm'] == 'physical_static':
            if policy.get('checkpoint'):
                require(sha256(policy['checkpoint']) == policy['checkpoint_sha256'], 'Checkpoint changed')
            frozen['policies'].append(policy)
    require(len(frozen['policies']) == 8, 'Need4 light operating points plus4 static references')
    require([r['k'] for r in frozen['routes']] == [12, 16, 20, 24], 'Wrong static bank')
    for arm in ('light_bce', 'light_pairwise'):
        rows = [p for p in frozen['policies'] if p['arm'] == arm]
        require(sorted(p['reference_k'] for p in rows) == [12, 16], 'Missing operating point')
        require(all(p['tolerance'] == .01 for p in rows), 'Tolerance changed')
    write(out/'frozen_policies.json', frozen)
    return frozen


def guarded_worker(rank, out_text, inbox, messages):
    try:
        out = Path(out_text); cfg = load(out/'protocol.json')
        cpus = pin(rank)
        from transformers import AutoModelForCausalLM
        records = read_rows(out/'private_ordered_inputs.jsonl')
        frozen = load(out/'frozen_policies.json'); routes = frozen['routes']
        selected = set(cfg['policies_by_rank'][str(rank)])
        policies = [p for p in frozen['policies'] if p['policy_id'] in selected]
        require(len(policies) == 6, 'Expected2 light policies and4 static')
        model = AutoModelForCausalLM.from_pretrained(cfg['model'], local_files_only=True,
            torch_dtype=torch.float16, attn_implementation='sdpa').eval().requires_grad_(False)
        runtime = Runtime(model, f'cuda:{rank}')
        if cfg['probe']:
            checks = engineering(runtime, routes, records[0])
            write(out/f'engineering_{rank}.json', {'passed': True, 'checks': checks})
        runtime.activate([], False)
        # Materialize decisions without labels or outcome lookup. Model/thresholds
        # are already frozen. These are only replay expectations, never a policy.
        expected_actions = {}
        with torch.inference_mode():
            for policy in policies:
                if policy['kind'] == 'static':
                    actions = [policy['static_route_index']]*len(records)
                else:
                    router = load_predictor(policy, runtime.device)
                    prepared = {**policy, '_cost_profile': policy['cost_profile']}
                    actions = [choose_policy(prepared,
                        score_router(model, router, policy['predictor'], record, runtime.device),
                        len(record['route_ids'])) for record in records]
                    del router
                expected_actions[policy['policy_id']] = dict(zip([r['global_id'] for r in records], actions))
        write(out/f'private_expected_routes_{rank}.json', expected_actions)
        messages.put({'event': 'ready', 'rank': rank})
        require(inbox.get() == 'timing', 'Bad start barrier')
        # All actions have been materialized before opening heldout score labels.
        labels = {r['global_id']: r for r in read_rows(out/'private_expected_labels.jsonl')}
        with (out/f'private_trials_{rank}.jsonl').open('x') as stream:
            for repeat in range(cfg['repeats']):
                shift = (rank+repeat) % len(policies)
                for policy in policies[shift:]+policies[:shift]:
                    started = time.time()
                    row = one_trial(runtime, policy, routes, records, repeat, rank)
                    row['started_unix'] = started; row['finished_unix'] = time.time()
                    for request in row['requests']:
                        require(request['route_index'] == expected_actions[policy['policy_id']][request['global_id']],
                            'Frozen singleton route replay changed')
                        label = labels[request['global_id']]['routes'][request['route_index']]
                        require(np.allclose(request['scores'], label['scores'], rtol=0, atol=1e-6), 'Scoring drift')
                        require(request['correct'] == label['correct'], 'Correctness drift')
                    stream.write(json.dumps(row, allow_nan=False)+'\n'); stream.flush()
                    messages.put({'event': 'trial', **{k: row[k] for k in ('rank', 'policy_id', 'repeat',
                        'accuracy', 'dataset_seconds', 'mean_k')}})
        runtime.empty()
        write(out/f'worker_{rank}.json', {'passed': True, 'rank': rank, 'cpu_ids': cpus,
            'threads': torch.get_num_threads(), 'policies': len(policies), 'repeats': cfg['repeats'],
            'trial_sha256': sha256(out/f'private_trials_{rank}.jsonl'),
            'expected_routes_sha256': sha256(out/f'private_expected_routes_{rank}.json')})
        messages.put({'event': 'done', 'rank': rank})
    except BaseException:
        messages.put({'event': 'error', 'rank': rank, 'traceback': traceback.format_exc()})


def workers(out):
    context = mp.get_context('spawn'); messages = context.Queue()
    inboxes = [context.Queue() for _ in range(2)]
    children = [context.Process(target=guarded_worker, args=(rank, str(out), inboxes[rank], messages)) for rank in range(2)]
    try:
        for child in children:
            child.start()
        ready, done = set(), set()
        while len(done) < 2:
            try:
                row = messages.get(timeout=5)
            except queue.Empty:
                require(not any(p.exitcode not in (None, 0) for p in children), 'Worker crashed')
                require(any(p.is_alive() for p in children), 'Workers exited without receipts')
                continue
            print(json.dumps(row), flush=True)
            if row['event'] == 'error':
                raise RuntimeError(row['traceback'])
            if row['event'] == 'ready':
                require(row['rank'] not in ready, 'Duplicate ready')
                ready.add(row['rank'])
                if len(ready) == 2:
                    for inbox in inboxes:
                        inbox.put('timing')
            if row['event'] == 'done':
                require(row['rank'] not in done, 'Duplicate completion')
                done.add(row['rank'])
        for child in children:
            child.join(timeout=30)
        require(all(p.exitcode == 0 for p in children), 'Worker completion failed')
    finally:
        for child in children:
            if child.is_alive():
                child.terminate(); child.join(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--probe-run', type=Path)
    args = parser.parse_args()
    pin()
    out = Path(os.environ['NEUROBYPASS_RUN_DIR'])
    tracked = preserve(ROOT, out)
    hashes = {str(p): sha256(p) for p in dependencies()}
    frozen = freeze(out)
    write(out/'evaluation_commitment.json', {'source_sha256': hashes,
        'source_policy_sha256': frozen['source_sha256'],
        'frozen_policy_sha256': sha256(out/'frozen_policies.json'),
        'arms': ['light_bce', 'light_pairwise'], 'references_k': [12, 16],
        'repeats': 1 if args.probe else 3, 'probe': args.probe,
        'descriptive_goal': 'Lower sameGPU walltime with accuracy loss<=1pp; uncertainty reported separately',
        'scope': 'Reused Stage33 holdout; no fitting, checkpoint choice or recalibration',
        'committed_before_holdout_read_unix': time.time()})
    if not args.probe:
        require(args.probe_run is not None, 'Main run requires passed probe')
        require(load(args.probe_run/'verification.json')['passed'], 'Probe failed')
        probe_protocol = load(args.probe_run/'protocol.json')
        require(probe_protocol['source_sha256'] == hashes, 'Sources differ from passed probe')
        require(load(args.probe_run/'frozen_policies.json')['source_sha256'] == frozen['source_sha256'],
            'Policies differ from passed probe')
    manifest = load(LABELS/'labels_manifest.json')
    require(manifest['passed'] and not manifest['probe'], 'Need verified main labels')
    require(sha256(manifest['consolidated_labels_path']) == manifest['consolidated_labels_sha256'], 'Labels changed')
    require(sha256(LABELS/'bank.json') == manifest['bank_sha256'], 'Mask bank changed')
    records = partition(LABELS/'private_inputs.jsonl', 'holdout')
    require(len(records) == 768, 'Expected768 old holdout records')
    if args.probe:
        records = [r for task in ('piqa', 'hellaswag', 'winogrande')
            for r in [v for v in records if v['task'] == task][:4]]
    records = [records[i] for i in np.random.default_rng(ORDER_SEED).permutation(len(records))]
    identities = {r['global_id'] for r in records}
    require(len(identities) == len(records), 'Duplicate input ID')
    for split in ('train', 'calibration'):
        train_ids = {r['global_id'] for r in read_rows(ROOT/f'runs/stage33_route5_accuracy_20261116_03_router_main/private_{split}_labels.jsonl')}
        require(not identities&train_ids, 'Training or calibration overlap')
    expected = [r for r in partition(manifest['consolidated_labels_path'], 'holdout') if r['global_id'] in identities]
    require({r['global_id'] for r in expected} == identities, 'Incomplete expected labels')
    # The benchmark keeps gold solely for primary() correctness accounting.
    # score_router() receives only route_ids; no gold or likelihood enters routing.
    for name, rows in [('private_ordered_inputs.jsonl', records), ('private_expected_labels.jsonl', expected)]:
        with (out/name).open('x') as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False)+'\n')
    policies_by_rank = {str(rank): [p['policy_id'] for p in frozen['policies']
        if p['arm'] in (arm, 'physical_static')] for rank, arm in enumerate(('light_bce', 'light_pairwise'))}
    cfg = {'probe': args.probe, 'expected_records': len(records), 'repeats': 1 if args.probe else 3,
        'model': manifest['model'], 'source_sha256': hashes,
        'input_sha256': sha256(out/'private_ordered_inputs.jsonl'),
        'expected_labels_sha256': sha256(out/'private_expected_labels.jsonl'),
        'frozen_policy_sha256': sha256(out/'frozen_policies.json'),
        'source_policy_sha256': frozen['source_sha256'], 'policies_by_rank': policies_by_rank,
        'gpu_count': 2, 'cpu_count': 21, 'worker_cpu_count': 10, 'controller_cpu_count': 1,
        'ordered_seed': ORDER_SEED, 'primary_reference': 'physical static K12; K16 frozen fallback also reported',
        'primary_descriptive_goal': 'Lower sameGPU walltime with accuracy loss no greater than1pp; CI separately reported',
        'holdout_scope': 'Reused Stage33 train-source holdout. Previously observed Stage33 results, not a fresh untouched benchmark.',
        'no_new_training': True, 'no_recalibration': True, 'selected_after_holdout': False,
        'timing': 'MC likelihood scoring, full prompt embedding and routing included; setup separate; resident dynamic weights',
        'started_unix': time.time()}
    write(out/'protocol.json', cfg)
    try:
        workers(out)
        require(sha256(out/'frozen_policies.json') == cfg['frozen_policy_sha256'], 'Frozen policies changed')
        for path, digest in hashes.items():
            require(sha256(path) == digest, f'Source changed: {path}')
        summarize(out, None if args.probe else ROOT/'analysis'/f'{out.name}_results.zh-CN.md')
        verify_preserved(out, tracked)
        write(out/'verification.json', {'passed': True, 'existing_files_preserved': len(tracked),
            'no_fit_or_recalibration': True, 'frozen_route_replay': True, 'expected_score_replay': True,
            'completed_unix': time.time()})
        print(json.dumps({'event': 'stage35_complete', 'probe': args.probe, 'run': str(out)}), flush=True)
    except BaseException:
        write(out/'failure.json', {'traceback': traceback.format_exc(), 'unix': time.time()})
        raise


if __name__ == '__main__':
    main()
