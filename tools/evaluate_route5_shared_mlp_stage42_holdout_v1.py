"""One-time frozen Stage42 MLP evaluation on the historical Stage36 holdout.

--freeze hashes the input bytes without parsing them, records the exact router,
policy, code and planned run directory, and states that Stage37 previously
evaluated this partition. The GPU mode validates that commitment before it
parses the input file. No threshold or model selection occurs in this program.
"""
import os
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
              'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_name] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

import argparse
import gc
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from budget_runtime_v3 import Runtime
from full_context_core_v1 import prompt_embeddings
from full_context_experiment_v1 import (Workers, preserve, read_lines, resources,
    setup_worker, thread_record, verify_preserved, write)
from horizontal_quality_v3 import pin_threads
from measure_route5_shared_mlp_stage42_v3 import RuntimeRouter
from route5_accuracy_labels_v2 import load, primary_values, require
from route5_certified_cache_v1 import cached_score
from route5_compact_resident_v1 import CompactResident
from stage1_benchmark_v2 import sha256, stamp


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'runs/stage36_expanded_data_20261207_01'
STAGE36_MANIFEST = DATA / 'data_manifest.json'
STAGE42_TRAIN = ROOT / 'runs/stage42_shared_mlp_20261216_01'
STAGE42_MAIN = ROOT / 'runs/stage42_shared_mlp_20261216_01_main'
STAGE37_MAIN = ROOT / 'runs/stage37_scale_eval_20261207_01_main'
LABELS = ROOT / 'runs/stage41_fine_20261209_01_labels_main'
HOLDOUT = DATA / 'private_holdout_inputs.jsonl'
PROTOCOL = ROOT / 'analysis/stage42_shared_mlp_holdout_protocol_20261216.json'
REPORT = ROOT / 'analysis/STAGE42_SHARED_MLP_HISTORICAL_HOLDOUT_20261216.zh-CN.md'
KS = [12, 14, 16, 18, 20, 22, 24]
ORDER_SEED = 421587
BOOTSTRAP_SEED = 421588


def sha(path):
    return sha256(Path(path))


def read_json(path):
    return json.loads(Path(path).read_text())


def prepare_protocol(planned_run):
    manifest = read_json(STAGE36_MANIFEST)
    stage36_verify = read_json(DATA / 'verification.json')
    stage42_train_verify = read_json(STAGE42_TRAIN / 'verification.json')
    stage42_runtime_verify = read_json(STAGE42_MAIN / 'verification.json')
    stage42_summary = read_json(STAGE42_TRAIN / 'summary.json')
    stage42_policy = read_json(STAGE42_TRAIN / 'frozen_policy.json')
    stage37_summary = read_json(STAGE37_MAIN / 'summary.json')
    stage37_protocol = read_json(STAGE37_MAIN / 'protocol.json')
    bank = read_json(LABELS / 'bank.json')
    expected_holdout_sha = manifest['artifact_sha256']['private_holdout_inputs.jsonl']
    require(manifest['passed'] and stage36_verify['passed'], 'Stage36 data manifest failed')
    require(manifest['counts']['holdout'] == 1536, 'Unexpected holdout count')
    require(sha(HOLDOUT) == expected_holdout_sha, 'Holdout bytes differ from frozen Stage36 manifest')
    require(stage42_train_verify['passed'] and stage42_runtime_verify['passed'],
            'Stage42 MLP training/runtime verification failed')
    require(stage42_summary['passes_locked_calibration_gate'], 'Stage42 did not pass its frozen calibration gate')
    require(stage42_policy['policy'] == {'kind': 'mlp_policy', 'lambda': .08},
            'Stage42 policy changed')
    require(stage37_summary['partition'] == 'holdout' and stage37_protocol['partition'] == 'holdout',
            'Expected evidence that Stage37 already used this historical partition')
    require(stage37_summary['records'] == 1536, 'Unexpected Stage37 historical holdout coverage')
    require([r['k'] for r in bank['routes']] == KS, 'Candidate bank changed')

    dependencies = [Path(__file__), ROOT / 'tools/measure_route5_shared_mlp_stage42_v3.py',
        ROOT / 'tools/train_route5_shared_mlp_stage42_v1.py',
        ROOT / 'tools/route5_direct_pair_router_v1.py', ROOT / 'tools/route5_light_router_v1.py',
        ROOT / 'tools/route5_compact_resident_v1.py', ROOT / 'tools/route5_certified_cache_v1.py',
        ROOT / 'tools/budget_runtime_v3.py', ROOT / 'tools/full_context_core_v1.py',
        ROOT / 'tools/full_context_experiment_v1.py', ROOT / 'tools/run_with_resources_v2.py']
    inputs = [HOLDOUT, STAGE36_MANIFEST, DATA / 'verification.json',
        STAGE42_TRAIN / 'summary.json', STAGE42_TRAIN / 'frozen_policy.json',
        STAGE42_TRAIN / 'verification.json', STAGE42_MAIN / 'private_router.pth',
        STAGE42_MAIN / 'protocol.json', STAGE42_MAIN / 'verification.json',
        LABELS / 'bank.json', LABELS / 'verification.json',
        STAGE37_MAIN / 'summary.json', STAGE37_MAIN / 'protocol.json']
    hashes = {str(p): sha(p) for p in dependencies + inputs}
    return {'passed': True, 'stage': 42, 'kind': 'frozen_router_historical_holdout_recheck',
        'committed_at_unix': time.time(), 'planned_run_directory': str(planned_run.resolve()),
        'holdout_input_sha256': expected_holdout_sha,
        'source_input_sha256': hashes,
        'router_checkpoint_sha256': sha(STAGE42_MAIN / 'private_router.pth'),
        'router_tensor_sha256': read_json(STAGE42_MAIN / 'protocol.json')['router_tensor_sha256'],
        'policy': stage42_policy['policy'], 'actions_k': KS,
        'expected_records': 1536, 'expected_task_counts': {'piqa': 512, 'hellaswag': 512, 'winogrande': 512},
        'gpu_repeats': 3, 'gpu_count': 4, 'cpu_count': 42,
        'selection_or_tuning_on_holdout': False,
        'prior_use_disclosure': 'Stage37 already evaluated this same Stage36 holdout for older frozen routers. Stage42 did not train or tune on these rows; this is a frozen Stage42 policy recheck, not a pristine project-wide independent test.',
        'holdout_parsed_or_scored_at_freeze': False,
        'primary_comparison': 'real four-GPU full-dataset wall time and paired accuracy vs physical static K12; no policy changes after results.'}


def worker(rank, cfg, inbox, messages):
    setup_worker(rank)
    from transformers import AutoModelForCausalLM
    out = Path(cfg['out'])
    records = read_lines(out / 'private_ordered_inputs.jsonl')[rank::4]
    model = AutoModelForCausalLM.from_pretrained(cfg['model'], local_files_only=True,
        torch_dtype=torch.float16, attn_implementation='sdpa').eval().requires_grad_(False)
    runtime = Runtime(model, f'cuda:{rank}')
    device = runtime.device
    checkpoint = torch.load(cfg['checkpoint'], map_location='cpu', weights_only=True)
    router = RuntimeRouter(checkpoint, device).eval().requires_grad_(False)
    routes = cfg['routes']
    policies = cfg['policies']
    messages.put({'kind': 'ready', 'rank': rank})
    require(inbox.get() == {'kind': 'run'}, 'Unexpected worker barrier')
    trials = []
    with torch.inference_mode():
        for repeat in range(3):
            shift = (rank + repeat) % len(policies)
            ordered = policies[shift:] + policies[:shift]
            for policy in ordered:
                runtime.empty()
                torch.cuda.synchronize(device)
                tick = time.perf_counter()
                if policy['kind'] == 'static':
                    runtime.activate(routes[0]['skips'], True)
                    compact = None
                else:
                    runtime.activate([], False)
                    compact = CompactResident(model, [r['skips'] for r in routes])
                torch.cuda.synchronize(device)
                setup_seconds = time.perf_counter() - tick
                torch.cuda.reset_peak_memory_stats(device)

                requests = []
                torch.cuda.synchronize(device)
                started = time.perf_counter()
                for record in records:
                    input_ids = torch.tensor(record['route_ids'], dtype=torch.long, device=device)[None]
                    if policy['kind'] == 'static':
                        route_index = 0
                        result = cached_score(model, record, [], device)
                    else:
                        embedding = prompt_embeddings(model, input_ids)[0]
                        route_index = router.route(embedding)
                        del embedding
                        with compact.route(route_index):
                            result = cached_score(model, record, [], device)
                    answer = primary_values(record, result['scores'])
                    requests.append({'global_id': record['global_id'], 'task': record['task'],
                        'route_index': route_index, 'k': routes[route_index]['k'],
                        'correct': int(answer['correct']), 'peak_kv_bytes': int(result['peak_kv_bytes'])})
                    del input_ids
                torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - started
                trial = {'name': policy['name'], 'kind': policy['kind'], 'repeat': repeat,
                    'rank': rank, 'records': len(records), 'dataset_seconds': elapsed,
                    'setup_seconds': setup_seconds,
                    'correct': int(sum(r['correct'] for r in requests)),
                    'accuracy': float(np.mean([r['correct'] for r in requests])),
                    'mean_k': float(np.mean([r['k'] for r in requests])),
                    'route_counts': {str(k): int(sum(r['k'] == k for r in requests)) for k in KS},
                    'peak_allocated_bytes': int(torch.cuda.max_memory_allocated(device)),
                    'peak_reserved_bytes': int(torch.cuda.max_memory_reserved(device)),
                    'requests': requests}
                with (out / f'private_trial_{rank}_{repeat}_{policy["name"]}.json').open('x') as f:
                    json.dump(trial, f, ensure_ascii=False, indent=2, allow_nan=False)
                    f.write('\n')
                trials.append({k: v for k, v in trial.items() if k != 'requests'})
                del compact
                gc.collect()
                messages.put({'kind': 'progress', 'rank': rank, 'phase': 'stage42_holdout',
                    'policy': policy['name'], 'repeat': repeat, 'seconds': elapsed})
    runtime.empty()
    write(out / f'worker_{rank}.json', {'passed': True, 'rank': rank,
        'trials': trials, **thread_record()})
    messages.put({'kind': 'done', 'rank': rank})
    require(inbox.get() is None, 'Unexpected trailing command')


def paired_ci(static_map, dynamic_map):
    task_names = sorted({item['task'] for item in static_map.values()})
    deltas = {task: np.array([dynamic_map[key]['correct'] - value['correct']
        for key, value in static_map.items() if value['task'] == task], dtype=float)
        for task in task_names}
    if any(len(deltas[t]) != 512 for t in task_names):
        raise ValueError('Paired holdout task counts differ from freeze')
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    reps = np.empty(10000, dtype=float)
    for i in range(len(reps)):
        sampled = [rng.choice(deltas[t], size=len(deltas[t]), replace=True) for t in task_names]
        reps[i] = 100 * np.concatenate(sampled).mean()
    return [float(v) for v in np.quantile(reps, [.025, .975])]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--freeze', action='store_true', help='Hash inputs and commit the one-time holdout plan without parsing holdout rows')
    ap.add_argument('--protocol', type=Path, default=PROTOCOL)
    ap.add_argument('--planned-run', type=Path)
    args = ap.parse_args()
    if args.freeze:
        if args.planned_run is None:
            ap.error('--freeze requires --planned-run')
        frozen = prepare_protocol(args.planned_run)
        args.protocol.parent.mkdir(parents=True, exist_ok=True)
        with args.protocol.open('x') as f:
            json.dump(frozen, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write('\n')
        print(json.dumps({'event': 'stage42_holdout_frozen',
            'protocol': str(args.protocol), 'holdout_sha256': frozen['holdout_input_sha256'],
            'planned_run_directory': frozen['planned_run_directory'],
            'holdout_parsed_or_scored': False}, ensure_ascii=False), flush=True)
        return

    frozen = read_json(args.protocol)
    if not frozen['passed'] or frozen['holdout_parsed_or_scored_at_freeze'] is not False:
        raise ValueError('Invalid holdout freeze receipt')
    out = Path(os.environ['NEUROBYPASS_RUN_DIR']).resolve()
    if str(out) != frozen['planned_run_directory']:
        raise ValueError('Run directory differs from the frozen commitment')
    for path, expected in frozen['source_input_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Frozen source/input changed: ' + path)
    if sha(HOLDOUT) != frozen['holdout_input_sha256']:
        raise ValueError('Frozen holdout bytes changed')

    # The frozen commitment is now checked; only now parse the held-out records.
    manifest = read_json(STAGE36_MANIFEST)
    inputs = read_lines(HOLDOUT)
    expected_count = int(frozen['expected_records'])
    require(len(inputs) == expected_count, 'Holdout row count differs from commitment')
    task_counts = {task: sum(row['task'] == task for row in inputs)
                   for task in frozen['expected_task_counts']}
    require(task_counts == frozen['expected_task_counts'], 'Holdout task counts differ from commitment')
    require(all(row['split'] == 'holdout' for row in inputs), 'Unexpected input split')
    order = np.random.default_rng(ORDER_SEED).permutation(len(inputs))
    inputs = [inputs[i] for i in order]
    cpus = resources()
    pin_threads(cpus[40:42]); torch.set_num_threads(1); torch.set_num_interop_threads(1)
    require(out.is_dir(), 'Resource launcher must create the run directory first')
    tracked = preserve(ROOT, out)
    bank = read_json(LABELS / 'bank.json')
    checkpoint = STAGE42_MAIN / 'private_router.pth'
    policies = [{'name': 'static_K12', 'kind': 'static'},
                {'name': 'stage42_shared_mlp', 'kind': 'dynamic'}]
    write(out / 'frozen_protocol.json', frozen)
    with (out / 'private_ordered_inputs.jsonl').open('x') as f:
        for row in inputs:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    cfg = {'out': str(out), 'model': bank['model'], 'routes': bank['routes'],
        'policies': policies, 'checkpoint': str(checkpoint), 'repeats': 3,
        'router_tensor_sha256': frozen['router_tensor_sha256'],
        'timing': 'Full input embedding plus MLP routing and selected-layer likelihood scoring, compared to physically compact static K12; fresh cache per candidate option.',
        'holdout_parsed_or_scored': True}
    write(out / 'protocol.json', cfg)
    with Workers(worker, cfg) as workers:
        workers.receive(4, 'ready'); workers.send_all({'kind': 'run'}); workers.receive(4, 'done')

    trials = []
    request_maps = {'static_K12': {}, 'stage42_shared_mlp': {}}
    repeated_decisions = {name: defaultdict(list) for name in request_maps}
    for rank in range(4):
        receipt = read_json(out / f'worker_{rank}.json')
        allowed = cpus[rank * 10:(rank + 1) * 10]
        require(receipt['passed'] and receipt['cpu_ids'] == allowed and receipt['threads'] == 10,
                'Worker CPU allocation mismatch')
        require(all(set(v) <= set(allowed) for v in receipt['thread_cpu_ids'].values()),
                'Worker thread escaped allocated CPUs')
        trials += receipt['trials']
        for repeat in range(3):
            for policy in policies:
                trial = read_json(out / f'private_trial_{rank}_{repeat}_{policy["name"]}.json')
                for item in trial['requests']:
                    request_maps[policy['name']][item['global_id']] = item
                    repeated_decisions[policy['name']][item['global_id']].append(
                        (item['route_index'], item['correct']))
    require(set(request_maps['static_K12']) == set(request_maps['stage42_shared_mlp']),
            'Static/dynamic holdout coverage differs')
    for key in request_maps['static_K12']:
        for name in request_maps:
            # Each held-out question has exactly three identical deterministic decisions.
            chosen = repeated_decisions[name][key]
            require(len(chosen) == 3 and len(set(chosen)) == 1,
                    'Decision or correctness changed across timing repeats')

    summaries = []
    for policy in policies:
        selected = [t for t in trials if t['name'] == policy['name']]
        require(len(selected) == 12 and all(t['records'] == 384 for t in selected),
                'Incomplete holdout timing coverage')
        parallel = [max(t['dataset_seconds'] for t in selected if t['repeat'] == i) for i in range(3)]
        serial = [sum(t['dataset_seconds'] for t in selected if t['repeat'] == i) for i in range(3)]
        correct = sum(t['correct'] for t in selected if t['repeat'] == 0)
        route_counts = {str(k): int(sum(t['route_counts'][str(k)] for t in selected if t['repeat'] == 0)) for k in KS}
        summaries.append({'name': policy['name'], 'records': 1536, 'correct': correct,
            'accuracy': correct / 1536,
            'parallel_wall_seconds_median': float(np.median(parallel)),
            'parallel_wall_seconds_repeats': parallel,
            'serial_equivalent_seconds_median': float(np.median(serial)),
            'serial_equivalent_seconds_repeats': serial,
            'setup_seconds_median_per_gpu': float(np.median([t['setup_seconds'] for t in selected])),
            'mean_k': float(np.mean([t['mean_k'] for t in selected if t['repeat'] == 0])),
            'route_counts': route_counts,
            'peak_allocated_bytes_max': max(t['peak_allocated_bytes'] for t in selected),
            'peak_reserved_bytes_max': max(t['peak_reserved_bytes'] for t in selected)})
    static = next(r for r in summaries if r['name'] == 'static_K12')
    dynamic = next(r for r in summaries if r['name'] == 'stage42_shared_mlp')
    for row in summaries:
        row['time_saving_vs_static_K12'] = 1 - row['parallel_wall_seconds_median'] / static['parallel_wall_seconds_median']
        row['delta_pp_vs_static_K12'] = 100 * (row['accuracy'] - static['accuracy'])
    ci = paired_ci(request_maps['static_K12'], request_maps['stage42_shared_mlp'])
    allocation = read_json(out / 'allocation.json')
    require(len(allocation['gpu_indices']) == 4 and allocation['cpu_count'] == 42,
            'Unexpected resource allocation')
    result = {'passed': True, 'policies': summaries,
        'paired_accuracy_delta_ci95_pp_task_stratified': ci,
        'gpu_indices': allocation['gpu_indices'],
        'cpu_ids': cpus, 'holdout_prior_use': frozen['prior_use_disclosure'],
        'scope': 'One-time frozen Stage42 policy recheck on Stage36 heldout split; Stage37 had previously measured this split for older frozen routes.',
        'holdout_parsed_or_scored': True, 'policy_or_threshold_changed_after_results': False,
        'router_tensor_sha256': frozen['router_tensor_sha256']}
    write(out / 'summary.json', result)
    write(out / 'verification.json', {'passed': True, 'holdout_commitment_verified': True,
        'frozen_router_and_threshold_used': True, 'same_inputs_for_static_and_dynamic': True,
        'decisions_and_correctness_repeated_identically': True,
        'source_input_hashes_preserved': all(sha(p) == h for p, h in frozen['source_input_sha256'].items()),
        'holdout_parsed_or_scored': True})
    write(out / 'holdout_completion.json', {'passed': True, 'protocol_sha256': sha(args.protocol),
        'run_directory': str(out), 'completed_unix': time.time(),
        'policy_or_threshold_changed_after_results': False})
    verify_preserved(out, tracked)

    report = ['# Stage42：共享 MLP 路由器历史留出复核', '',
        'Stage42 的共享 MLP、K 档、阈值和代码已冻结后，在 Stage36 的 1,536 道同源留出题上，与静态 K12 进行四卡交错实测。动态计时包含全文 embedding、MLP 决策和实际层执行；峰值为 PyTorch allocated。', '',
        '**数据说明：Stage37 已经用同一留出分区评估过较早的冻结路由器。Stage42 没有用这些题训练或调参，因此这里是对当前冻结模型的回顾性留出复核，不能称为项目首次使用的全新独立测试。**', '',
        '| 方案 | 正确率 | 相对 K12 | 平均 K | 4卡墙钟中位数 | 相对耗时变化 | 峰值显存 GiB |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for row in summaries:
        report.append(f"| {row['name']} | {row['accuracy']*100:.2f}% | {row['delta_pp_vs_static_K12']:+.3f} pp | {row['mean_k']:.2f} | {row['parallel_wall_seconds_median']:.3f}s | {-row['time_saving_vs_static_K12']*100:+.2f}% | {row['peak_allocated_bytes_max']/1024**3:.2f} |")
    report += ['', f"逐题配对准确率差的任务分层 bootstrap 95% 区间为 [{ci[0]:+.3f}, {ci[1]:+.3f}] pp。", '',
        '协议与冻结回执：`analysis/stage42_shared_mlp_holdout_protocol_20261216.json`。运行目录：`runs/stage42_shared_mlp_20261216_01_holdout`。未据此修改模型或阈值。']
    REPORT.write_text('\n'.join(report) + '\n')
    stamp('stage42_historical_holdout_complete', policies=summaries, ci95_pp=ci)


if __name__ == '__main__':
    main()
