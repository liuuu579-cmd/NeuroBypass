"""Stage34 bounded validation pilot: full-prompt light routing and compact dispatch.

Immutable Stage33 train/calibration inputs only. No holdout outcomes are opened.
All arms and operating points are reported; calibration is development evidence.
Run under run_with_resources_v2 with two GPUs /21 CPUs.
"""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import argparse
from collections import Counter, defaultdict
import gc
import json
import multiprocessing as mp
from pathlib import Path
import queue
import subprocess
import sys
import time
import traceback

import numpy as np
import torch
from budget_runtime_v3 import Runtime, generation
from full_context_core_v1 import prompt_embeddings
from full_context_experiment_v1 import preserve, verify_preserved, write
from horizontal_quality_v3 import pin_threads
from route5_accuracy_router_v2 import (LAMBDAS, accuracy_time, choose_policy,
    load_router as load_old, predict_probabilities, predict_costs, read_rows,
    row_targets, sha256)
from route5_accuracy_runtime_v3 import primary
from route5_certified_cache_v1 import cached_score
from route5_compact_resident_v1 import CompactResident
from route5_light_router_v1 import load_router as load_light, predict_scores

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT/'runs/stage33_route5_accuracy_20261116_03_router_main'
LABELS = ROOT/'runs/stage33_route5_accuracy_20261116_03_labels_main'
SEED = 340579


def load(path):
    return json.loads(Path(path).read_text())


def require(value, message):
    if not value:
        raise ValueError(message)


def pin(rank=None):
    ids = list(map(int, os.environ['NEUROBYPASS_CPU_IDS'].split(',')))
    require(len(ids) == 21 and os.environ['NEUROBYPASS_GPU_COUNT'] == '2', 'Need2 GPUs/21 CPUs')
    chosen = ids[20:] if rank is None else ids[10*rank:10*(rank+1)]
    pin_threads(chosen)
    torch.set_num_threads(len(chosen))
    torch.set_num_interop_threads(1)
    if rank is not None:
        torch.cuda.set_device(rank)
    return chosen


def selected_inputs(split):
    # Keep only the authorized development partitions; holdout is never returned.
    result = []
    with (LABELS/'private_inputs.jsonl').open() as stream:
        for line in stream:
            # Original JSONL serializer emits this exact metadata field. Skip
            # other partitions before decoding any option, gold or token data.
            if f'"split": "{split}"' not in line:
                continue
            row = json.loads(line)
            if row['split'] == split:
                result.append(row)
    return result


def score_router(model, router, kind, record, device):
    ids = torch.tensor(record['route_ids'], dtype=torch.long, device=device)[None]
    emb = prompt_embeddings(model, ids)[0]
    prediction = (predict_probabilities(router, [emb], device, batch=1) if kind == 'old'
        else predict_scores(router, [emb], device, batch=1))[0]
    return prediction


def load_predictor(policy, device):
    if policy['kind'] == 'static':
        return None
    return (load_old if policy['predictor'] == 'old' else load_light)(policy['checkpoint'], device)


def calibrate(arm, scores, rows, routes, profile, checkpoint, overhead):
    costs = predict_costs(profile, [r['prompt_tokens'] for r in rows])
    targets = row_targets(rows)
    result = []
    for ref in (0, 1):
        base = {'arm': arm, 'predictor': 'light', 'reference_route_index': ref,
            'reference_k': routes[ref]['k'], 'reference_cost_seconds': float(costs[:, ref].mean()),
            'checkpoint': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint),
            'tolerance': .01, 'dispatch': 'compact', 'cost_profile': profile}
        candidates = []
        for lam in LAMBDAS:
            policy = {**base, 'kind': 'router', 'lambda': lam}
            actions = (scores-lam*costs/base['reference_cost_seconds']).argmax(1)
            metrics = accuracy_time(rows, actions, costs, routes)
            metrics['estimated_with_routing_seconds'] = metrics['estimated_total_seconds']+len(rows)*overhead
            candidates.append((policy, metrics, actions))
        for index in range(4):
            policy = {**base, 'kind': 'static', 'static_route_index': index, 'lambda': None}
            actions = np.full(len(rows), index)
            metrics = accuracy_time(rows, actions, costs, routes)
            metrics['estimated_with_routing_seconds'] = metrics['estimated_total_seconds']
            candidates.append((policy, metrics, actions))
        feasible = [item for item in candidates if item[1]['accuracy']+1e-12 >= targets[:, ref].mean()-.01]
        policy, metrics, actions = min(feasible, key=lambda item: (
            item[1]['estimated_with_routing_seconds'], -item[1]['accuracy'], item[0]['kind'] != 'static',
            item[0].get('lambda') or 0.))
        policy.update({'policy_id': f'{arm}_ref{ref}_tol01', 'calibration': metrics,
            'calibration_actions': dict(zip([r['global_id'] for r in rows], map(int, actions))),
            'train_routing_seconds_per_request': overhead,
            'selection': 'Calibration minimum train-profile cost plus measured training-input routing latency, within1pp of static; fallback included'})
        result.append(policy)
    return result


def prepare(out):
    pin(0)
    from transformers import AutoModelForCausalLM
    rows = read_rows(OLD/'private_calibration_labels.jsonl')
    require(all(r['split'] == 'calibration' for r in rows), 'Wrong calibration split')
    by_id = {r['global_id']: r for r in selected_inputs('calibration')}
    records = [by_id[r['global_id']] for r in rows]
    train = selected_inputs('train')
    chosen = np.random.default_rng(SEED).permutation(len(train))[:48]
    latency_records = [train[i] for i in chosen]
    bank = load(LABELS/'bank.json'); routes = bank['routes']
    model = AutoModelForCausalLM.from_pretrained(load(LABELS/'labels_manifest.json')['model'],
        local_files_only=True, torch_dtype=torch.float16, attn_implementation='sdpa').eval().requires_grad_(False)
    runtime = Runtime(model, 'cuda:0'); runtime.activate([], False)
    compact = CompactResident(model, [r['skips'] for r in routes])
    profile = load(OLD/'train_cost_profile.json')
    # The light trainer writes this stable, small interface; no outcome lookup in inference.
    learned = load(out/'light/training_summary.json')['arms']
    original = load(OLD/'frozen_policies.json')['policies']
    old_policies = [p for p in original if p['arm'] == 'prompt_s579' and
        p['reference_route_index'] in (0, 1) and abs(p['tolerance']-.01) < 1e-12]
    require(len(old_policies) == 2, 'Missing original controls')
    predictors = [{'arm': 'original_s579', 'checkpoint': old_policies[0]['checkpoint'], 'predictor': 'old'}]
    predictors += [{'arm': a['arm'], 'checkpoint': a['checkpoint'], 'predictor': 'light'} for a in learned]
    timings, policies, predictions = {}, [], {}
    with torch.inference_mode():
        for entry in predictors:
            router = (load_old if entry['predictor'] == 'old' else load_light)(entry['checkpoint'], 'cuda:0')
            for record in latency_records[:4]:
                score_router(model, router, entry['predictor'], record, 'cuda:0')
            values = []
            dummy = {'kind': 'router', 'lambda': .1, 'reference_cost_seconds': .12,
                'cost_profile': profile, '_cost_profile': profile}
            for repeat in range(3):
                for record in latency_records:
                    torch.cuda.synchronize(); start = time.perf_counter()
                    score = score_router(model, router, entry['predictor'], record, 'cuda:0')
                    index = choose_policy(dummy, score, len(record['route_ids']))
                    with compact.route(index):
                        pass
                    torch.cuda.synchronize(); values.append(time.perf_counter()-start)
            timings[entry['arm']] = {'mean_seconds': float(np.mean(values)),
                'median_seconds': float(np.median(values)), 'p95_seconds': float(np.quantile(values, .95)),
                'samples': len(values), 'inputs': [r['global_id'] for r in latency_records],
                'includes': ['input_tensor', 'full_embedding', 'router', 'cpu_scores', 'decision', 'compact_dispatch']}
            scores = np.asarray([score_router(model, router, entry['predictor'], record, 'cuda:0') for record in records])
            predictions[entry['arm']] = scores.tolist()
            if entry['predictor'] == 'light':
                policies.extend(calibrate(entry['arm'], scores, rows, routes, profile,
                    entry['checkpoint'], timings[entry['arm']]['mean_seconds']))
            else:
                for old in old_policies:
                    actions = [choose_policy({**old, '_cost_profile': profile}, score, len(record['route_ids']))
                        for score, record in zip(scores, records)]
                    for mode in ('bypass', 'compact'):
                        policies.append({**old, 'policy_id': old['policy_id']+'_'+mode,
                            'predictor': 'old', 'dispatch': mode, 'cost_profile': profile,
                            'calibration_actions': dict(zip([r['global_id'] for r in rows], map(int, actions))),
                            'selection': 'Unchanged Stage33 frozen policy; identical choices across dispatch controls'})
            del router; gc.collect()
    for route in routes:
        policies.append({'policy_id': f'static_K{route["k"]}', 'arm': 'physical_static',
            'kind': 'static', 'static_route_index': route['index'], 'reference_route_index': route['index'],
            'reference_k': route['k'], 'tolerance': 0., 'dispatch': 'physical'})
    del compact
    runtime.empty()
    write(out/'routing_latency.json', timings)
    write(out/'private_calibration_predictions.json', {'global_ids': [r['global_id'] for r in rows], 'scores': predictions})
    write(out/'frozen_policies.json', {'policies': policies, 'routes': routes,
        'calibration_records': len(records), 'frozen_unix': time.time(),
        'evaluation': 'Calibration development only; no heldout generalization claim'})
    print(json.dumps({'event': 'stage34_policies_frozen', 'policies': len(policies),
        'light_kinds': [(p['policy_id'], p['kind']) for p in policies if p.get('predictor') == 'light'],
        'latency_ms': {k: 1000*v['mean_seconds'] for k, v in timings.items()}}), flush=True)


def engineering(runtime, routes, record):
    model, device = runtime.model, runtime.device
    runtime.activate([], False)
    compact = CompactResident(model, [r['skips'] for r in routes])
    original = list(model.model.decoder.layers)
    checks = []
    with torch.inference_mode():
        ids = torch.tensor(record['route_ids'], dtype=torch.long, device=device)[None]
        for index, route in enumerate(routes):
            reference = cached_score(model, record, route['skips'], device, check=True)
            digest, _ = generation(model, ids, route['skips'], 4)
            with compact.route(index):
                actual = cached_score(model, record, [], device)
                other, _ = generation(model, ids, [], 4)
            require(reference['scores'] == actual['scores'] and digest == other, 'Compact path numerical mismatch')
            require(list(model.model.decoder.layers) == original and model.config.num_hidden_layers == 40,
                'Compact path failed to restore original layout')
            require(all(layer.self_attn.layer_idx == i for i, layer in enumerate(original)), 'Original cache indices not restored')
            checks.append({'k': route['k'], 'exact_scores': True, 'generation_equal': True,
                'reference_precision': reference['cached_serial_precision']})
    return checks


def one_trial(runtime, policy, routes, records, repeat, rank):
    physical = policy['kind'] == 'static'
    runtime.empty(); torch.cuda.synchronize(runtime.device)
    start = time.perf_counter()
    runtime.activate(routes[policy['static_route_index']]['skips'] if physical else [], physical)
    torch.cuda.synchronize(runtime.device); setup = time.perf_counter()-start
    router = load_predictor(policy, runtime.device)
    model, device = runtime.model, runtime.device
    compact = None if physical else CompactResident(model, [r['skips'] for r in routes])
    prepared = {**policy, '_cost_profile': policy.get('cost_profile')}
    def request(record):
        begin = time.perf_counter()
        scores = None if physical else score_router(model, router, policy['predictor'], record, device)
        index = choose_policy(prepared, scores, len(record['route_ids']))
        routed = time.perf_counter()
        if physical:
            result = cached_score(model, record, [], device)
        elif policy['dispatch'] == 'compact':
            with compact.route(index):
                result = cached_score(model, record, [], device)
        else:
            result = cached_score(model, record, routes[index]['skips'], device)
        torch.cuda.synchronize(device)
        return {'global_id': record['global_id'], 'route_index': index, 'k': routes[index]['k'],
            'correct': primary(record, result['scores']), 'scores': result['scores'],
            'route_seconds': routed-begin, 'request_seconds': time.perf_counter()-begin}
    with torch.inference_mode():
        request(records[0])
        torch.cuda.reset_peak_memory_stats(device); torch.cuda.synchronize(device)
        start = time.perf_counter()
        requests = [request(record) for record in records]
        torch.cuda.synchronize(device); elapsed = time.perf_counter()-start
    row = {'policy_id': policy['policy_id'], 'arm': policy['arm'], 'kind': policy['kind'],
        'dispatch': 'physical' if physical else policy['dispatch'], 'rank': rank, 'repeat': repeat,
        'reference_route_index': policy['reference_route_index'], 'reference_k': policy['reference_k'],
        'dataset_seconds': elapsed, 'setup_seconds': setup, 'records': len(requests),
        'accuracy': float(np.mean([r['correct'] for r in requests])),
        'mean_k': float(np.mean([r['k'] for r in requests])),
        'route_counts': dict(Counter(str(r['k']) for r in requests)),
        'routing_seconds': sum(r['route_seconds'] for r in requests),
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(device), 'requests': requests}
    del router; gc.collect()
    return row


def worker(rank, out_text, probe, messages):
    try:
        cpus = pin(rank)
        from transformers import AutoModelForCausalLM
        out = Path(out_text); dest = out/('probe' if probe else 'calibration_runtime')
        frozen = load(out/'frozen_policies.json'); routes = frozen['routes']
        inputs = selected_inputs('calibration')
        if probe:
            inputs = [row for task in ('piqa', 'hellaswag', 'winogrande')
                for row in [r for r in inputs if r['task'] == task][:4]]
        records = [inputs[i] for i in np.random.default_rng(SEED).permutation(len(inputs))]
        model = AutoModelForCausalLM.from_pretrained(load(LABELS/'labels_manifest.json')['model'],
            local_files_only=True, torch_dtype=torch.float16, attn_implementation='sdpa').eval().requires_grad_(False)
        runtime = Runtime(model, f'cuda:{rank}')
        if probe:
            write(dest/f'engineering_{rank}.json', {'passed': True, 'checks': engineering(runtime, routes, records[0])})
        policies = [p for p in frozen['policies'] if p['arm'] == 'physical_static' or
            (p.get('predictor') == ('old' if rank == 0 else 'light'))]
        expected = {r['global_id']: r for r in read_rows(OLD/'private_calibration_labels.jsonl')}
        with (dest/f'private_trials_{rank}.jsonl').open('x') as stream:
            for repeat in range(1 if probe else 3):
                shift = (rank+repeat) % len(policies)
                for policy in policies[shift:]+policies[:shift]:
                    row = one_trial(runtime, policy, routes, records, repeat, rank)
                    for request in row['requests']:
                        label = expected[request['global_id']]['routes'][request['route_index']]
                        require(np.allclose(request['scores'], label['scores'], atol=1e-6, rtol=0), 'Task scores changed')
                        require(request['correct'] == label['correct'], 'Task correctness changed')
                        if 'calibration_actions' in policy:
                            require(request['route_index'] == policy['calibration_actions'][request['global_id']],
                                'Runtime policy differs from frozen decision')
                    stream.write(json.dumps(row, allow_nan=False)+'\n'); stream.flush()
                    messages.put({'event': 'trial', 'rank': rank, 'probe': probe,
                        **{k: row[k] for k in ('policy_id', 'repeat', 'accuracy', 'dataset_seconds', 'mean_k')}})
        runtime.empty()
        write(dest/f'worker_{rank}.json', {'passed': True, 'cpu_ids': cpus, 'policies': len(policies),
            'records': len(records), 'repeats': 1 if probe else 3})
        messages.put({'event': 'done', 'rank': rank})
    except BaseException:
        messages.put({'event': 'error', 'rank': rank, 'traceback': traceback.format_exc()})


def benchmark(out, probe):
    dest = out/('probe' if probe else 'calibration_runtime'); dest.mkdir()
    context = mp.get_context('spawn'); messages = context.Queue()
    workers = [context.Process(target=worker, args=(rank, str(out), probe, messages)) for rank in range(2)]
    try:
        for child in workers:
            child.start()
        done = set()
        while len(done) < 2:
            try:
                row = messages.get(timeout=5)
            except queue.Empty:
                require(not any(p.exitcode not in (None, 0) for p in workers), 'Worker process exited')
                require(any(p.is_alive() for p in workers), 'Workers exited without receipts')
                continue
            print(json.dumps(row), flush=True)
            if row['event'] == 'error':
                raise RuntimeError(row['traceback'])
            if row['event'] == 'done':
                done.add(row['rank'])
        for child in workers:
            child.join(timeout=30)
        require(all(p.exitcode == 0 for p in workers), 'Worker completion failed')
    finally:
        for child in workers:
            if child.is_alive():
                child.terminate(); child.join(timeout=10)
    groups = defaultdict(list)
    for rank in range(2):
        for row in read_rows(dest/f'private_trials_{rank}.jsonl'):
            groups[(rank, row['policy_id'])].append(row)
    summary = []
    for (rank, policy_id), trials in groups.items():
        first = trials[0]
        signature = [(r['global_id'], r['route_index'], r['correct']) for r in first['requests']]
        require(all([(r['global_id'], r['route_index'], r['correct']) for r in t['requests']] == signature for t in trials),
            'Choices or order changed across repetitions')
        summary.append({**{k: first[k] for k in ('rank', 'policy_id', 'arm', 'kind', 'dispatch', 'records',
            'accuracy', 'mean_k', 'route_counts', 'reference_k')}, 'repeats': len(trials),
            'seconds_mean': float(np.mean([t['dataset_seconds'] for t in trials])),
            'seconds_std': float(np.std([t['dataset_seconds'] for t in trials])),
            'routing_ms_per_request': float(np.mean([t['routing_seconds']/t['records']*1000 for t in trials])),
            'peak_allocated_bytes': max(t['peak_allocated_bytes'] for t in trials)})
    reference = {(r['rank'], r['reference_k']): r for r in summary if r['arm'] == 'physical_static'}
    for row in summary:
        base = reference[(row['rank'], row['reference_k'])]
        row['seconds_change_percent'] = 100*(row['seconds_mean']/base['seconds_mean']-1)
        row['accuracy_change_pp'] = 100*(row['accuracy']-base['accuracy'])
    write(dest/'summary.json', {'passed': True, 'probe': probe, 'rows': summary,
        'scope': 'Calibration reused for policy tuning; development evidence, not heldout confirmation',
        'timing': 'MC likelihood scoring incl full-prompt routing and compact dispatch; weights resident; physical static reference',
        'policies_sha256': sha256(out/'frozen_policies.json')})
    write(dest/'verification.json', {'passed': True, 'same_task_scores': True,
        'frozen_route_replay': True, 'repeat_consistency': True})
    if not probe:
        lines = ['# Stage34 全文轻量路由与执行开销小试', '',
            '仅使用 Stage33 的1536题训练集和384题校准集。此处为校准开发结果，不能作为泛化结论；未使用留出结果选择方案。', '',
            '每项策略与同GPU的物理静态比较；计时3次，包含全文embedding、路由与真实执行。旧路由同时测bypass/compact以分离执行变化。', '',
            '| 策略 | GPU | 实际类型 | 路径 | 准确率 | 秒数 | 相对静态耗时 | 平均剪层 |',
            '|---|---:|---|---|---:|---:|---:|---:|']
        for row in sorted(summary, key=lambda r: (r['rank'], r['policy_id'])):
            lines.append(f'| {row["policy_id"]} | {row["rank"]} | {row["kind"]} | {row["dispatch"]} | {row["accuracy"]:.2%} | {row["seconds_mean"]:.3f} | {row["seconds_change_percent"]:+.2f}% | {row["mean_k"]:.3f} |')
        lines += ['', '正的耗时变化表示更慢；静态回退如实标注。完整路由次数、峰值显存、重复计时方差和CPU资源记录保存在运行目录。',
            '', '成本校准已加入训练提示词实测路由开销；候选模型执行时间仍来自训练集估计，最终结论以本次实测为准。',
            '', '这是选择题评分，不是自由生成吞吐。动态模型权重常驻，未声称权重显存下降。']
        with (ROOT/'analysis'/f'{out.name}_results.zh-CN.md').open('x') as stream:
            stream.write('\n'.join(lines)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--stage', choices=('prepare',))
    args = parser.parse_args()
    out = (args.out or Path(os.environ['NEUROBYPASS_RUN_DIR'])).resolve()
    if args.stage == 'prepare':
        prepare(out); return
    pin()
    tracked = preserve(ROOT, out)
    sources = [Path(__file__), ROOT/'tools/route5_light_router_v1.py', ROOT/'tools/route5_compact_resident_v1.py',
        ROOT/'tools/route5_accuracy_router_v2.py', ROOT/'tools/route5_accuracy_runtime_v3.py',
        ROOT/'tools/route5_certified_cache_v1.py', ROOT/'tools/prompt_fixed_core_v1.py',
        ROOT/'tools/budget_runtime_v3.py', ROOT/'tools/run_with_resources_v2.py']
    write(out/'protocol.json', {'source_sha256': {str(p): sha256(p) for p in sources},
        'train_file': str(OLD/'private_train_labels.jsonl'), 'calibration_file': str(OLD/'private_calibration_labels.jsonl'),
        'input_sha256': {str(p): sha256(p) for p in (OLD/'private_train_labels.jsonl', OLD/'private_calibration_labels.jsonl',
            OLD/'train_cost_profile.json', LABELS/'bank.json')},
        'train_records': 1536, 'calibration_records': 384, 'holdout_usage': 'none',
        'references': [12, 16], 'accuracy_tolerance_pp': 1, 'gpu_count': 2, 'cpu_count': 21,
        'workers_cpu_count': 10, 'controller_cpu_count': 1, 'started_unix': time.time(),
        'stages': ['train_only_cv', 'train_routing_latency_and_calibration', 'engineering_probe', 'calibration_runtime'],
        'claim': 'Development pilot; report both arms and all predetermined operating points, including fallback'})
    ids = list(map(int, os.environ['NEUROBYPASS_CPU_IDS'].split(',')))
    def run(command, name):
        with (out/f'{name}.log').open('xb') as stream:
            child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                preexec_fn=lambda: os.sched_setaffinity(0, ids[:10]))
            print(json.dumps({'event': 'stage34_started', 'stage': name, 'pid': child.pid}), flush=True)
            require(child.wait() == 0, f'{name} failed; inspect {out/name}.log')
    try:
        run([sys.executable, '-B', '-u', str(ROOT/'tools/route5_light_router_v1.py'),
            '--train-file', str(OLD/'private_train_labels.jsonl'),
            '--calibration-file', str(OLD/'private_calibration_labels.jsonl'), '--out', str(out/'light')], 'train')
        run([sys.executable, '-B', '-u', str(Path(__file__).resolve()), '--out', str(out), '--stage', 'prepare'], 'prepare')
        benchmark(out, True)
        benchmark(out, False)
        verify_preserved(out, tracked)
        write(out/'verification.json', {'passed': True, 'preserved_original_files': len(tracked),
            'no_holdout_selection': True, 'completed_unix': time.time()})
        print(json.dumps({'event': 'stage34_complete', 'run': str(out)}), flush=True)
    except BaseException:
        write(out/'failure.json', {'traceback': traceback.format_exc(), 'unix': time.time()})
        raise


if __name__ == '__main__':
    main()
