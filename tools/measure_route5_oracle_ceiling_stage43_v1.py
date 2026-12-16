"""Stage43: measure the label-aware per-question route ceiling on development data.

This is an intentionally undeployable oracle: it sees all seven candidate
correctness labels before selecting one route for each question. A dynamic
oracle replay uses resident weights and compact layer lists, but excludes the
oracle lookup cost. Only the previously consumed Stage41 calibration split is
read; the historical holdout is never opened.
"""
import os
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

import argparse
import json
import multiprocessing as mp
import queue
import traceback
import time
from pathlib import Path

import numpy as np
import torch

from budget_runtime_v3 import Runtime
from full_context_experiment_v1 import read_lines, write
from horizontal_quality_v3 import pin_threads
from route5_accuracy_labels_v2 import primary_values
from route5_certified_cache_v1 import cached_score
from route5_compact_resident_v1 import CompactResident
from stage1_benchmark_v2 import sha256, stamp


ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / 'runs/stage41_fine_20261209_01_labels_main'
KS = [12, 14, 16, 18, 20, 22, 24]
SEED = 430421


def resources():
    if os.environ.get('NEUROBYPASS_GPU_COUNT') != '3' or os.environ.get('NEUROBYPASS_CPU_COUNT') != '32':
        raise ValueError('Use run_with_resources_v2.py with three GPUs /32 CPU cores')
    return list(map(int, os.environ['NEUROBYPASS_CPU_IDS'].split(',')))


def setup_worker(rank):
    allowed = resources()[rank * 10:(rank + 1) * 10]
    pin_threads(allowed)
    torch.set_num_threads(10)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(rank)


def guarded_worker(target, rank, config, inbox, messages):
    try:
        target(rank, config, inbox, messages)
    except BaseException:
        messages.put({'kind': 'error', 'rank': rank, 'traceback': traceback.format_exc()})


class Workers:
    def __init__(self, target, config):
        context = mp.get_context('spawn')
        self.messages = context.Queue()
        self.inboxes = [context.Queue() for _ in range(3)]
        self.processes = [context.Process(target=guarded_worker,
            args=(target, rank, config, self.inboxes[rank], self.messages)) for rank in range(3)]

    def __enter__(self):
        for process in self.processes:
            process.start()
        pin_threads(resources()[30:32])
        return self

    def receive(self, count, expected):
        rows = []
        while len(rows) < count:
            try:
                row = self.messages.get(timeout=5)
            except queue.Empty:
                if any(p.exitcode not in (None, 0) for p in self.processes) or all(p.exitcode is not None for p in self.processes):
                    raise RuntimeError('Workers exited before completion')
                continue
            if row['kind'] == 'error':
                raise RuntimeError(row['traceback'])
            if row['kind'] == 'progress':
                stamp('stage43_oracle_progress', **{k: v for k, v in row.items() if k != 'kind'})
                continue
            if row['kind'] != expected:
                raise ValueError('Unexpected worker phase: ' + row['kind'])
            rows.append(row)
        if len({row['rank'] for row in rows}) != count:
            raise ValueError('Duplicate worker completion')
        return rows

    def send_all(self, task):
        for inbox in self.inboxes:
            inbox.put(task)

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            for inbox in self.inboxes:
                inbox.put(None)
            for process in self.processes:
                process.join(timeout=30)
        for process in self.processes:
            if process.is_alive():
                process.terminate(); process.join(timeout=10)
            if process.is_alive():
                process.kill(); process.join(timeout=5)
        if exc_type is None and any(process.exitcode != 0 for process in self.processes):
            raise RuntimeError('Unclean worker shutdown')


def load(path):
    return json.loads(Path(path).read_text())


def exact_oracle(rows, minimum_correct):
    """Maximize total K subject to an exact aggregate correctness floor."""
    n = len(rows)
    neg = np.iinfo(np.int32).min
    previous = np.full(n + 1, neg, dtype=np.int32)
    previous[0] = 0
    back_correct = np.full((n + 1, n + 1), -1, dtype=np.int16)
    back_action = np.full((n + 1, n + 1), -1, dtype=np.int8)
    for i, row in enumerate(rows, start=1):
        following = np.full(n + 1, neg, dtype=np.int32)
        for prior in range(i):
            if previous[prior] == neg:
                continue
            for action, outcome in enumerate(row['routes']):
                correct = prior + int(outcome['correct'])
                value = int(previous[prior]) + int(outcome['k'])
                if value > following[correct]:
                    following[correct] = value
                    back_correct[i, correct] = prior
                    back_action[i, correct] = action
        previous = following
    feasible = np.flatnonzero(previous >= neg + 1)
    feasible = feasible[feasible >= minimum_correct]
    if len(feasible) == 0:
        raise ValueError('No oracle assignment satisfies the requested accuracy floor')
    best_correct = max(feasible, key=lambda c: (int(previous[c]), int(c)))
    choices = np.empty(n, dtype=np.int8)
    correct = int(best_correct)
    for i in range(n, 0, -1):
        action = int(back_action[i, correct])
        prior = int(back_correct[i, correct])
        if action < 0 or prior < 0:
            raise ValueError('Oracle dynamic-program reconstruction failed')
        choices[i - 1] = action
        correct = prior
    if correct != 0:
        raise ValueError('Oracle reconstruction did not return to initial state')
    return choices, int(best_correct), int(previous[best_correct])


def prepare(out, probe):
    receipt = load(LABELS / 'verification.json')
    bank = load(LABELS / 'bank.json')
    all_inputs = read_lines(LABELS / 'private_inputs.jsonl')
    all_labels = read_lines(LABELS / 'private_labels.jsonl')
    inputs = [row for row in all_inputs if row['split'] == 'calibration']
    labels = [row for row in all_labels if row['split'] == 'calibration']
    if not receipt['passed'] or receipt['holdout_parsed_or_scored']:
        raise ValueError('Stage41 label verification did not pass')
    if [route['k'] for route in bank['routes']] != KS:
        raise ValueError('Unexpected route bank')
    if len(inputs) != 1536 or len(labels) != 1536:
        raise ValueError('Unexpected calibration split size')
    input_map = {row['global_id']: row for row in inputs}
    label_map = {row['global_id']: row for row in labels}
    if set(input_map) != set(label_map):
        raise ValueError('Calibration input/label identities differ')
    records = [dict(label_map[key], gold=input_map[key]['gold'],
                    route_ids=input_map[key]['route_ids'],
                    sequence_ids=input_map[key]['sequence_ids'],
                    target_lengths=input_map[key]['target_lengths'],
                    normalization_lengths=input_map[key]['normalization_lengths'])
              for key in sorted(input_map)]
    # Match canonical fields used by the certified scorer while rejecting any
    # accidental substitution of another split.
    if any(row['split'] != 'calibration' for row in records):
        raise ValueError('Non-calibration row entered the oracle set')
    baseline_correct = sum(int(row['routes'][0]['correct']) for row in records)
    minimum_zero = baseline_correct
    minimum_one_pp = int(np.ceil((baseline_correct / len(records) - 0.01) * len(records) - 1e-9))
    if probe:
        selected = []
        for task in sorted({row['task'] for row in records}):
            selected.extend([row for row in records if row['task'] == task][:4])
        records = selected
        baseline_correct = sum(int(row['routes'][0]['correct']) for row in records)
        minimum_zero = baseline_correct
        minimum_one_pp = int(np.ceil((baseline_correct / len(records) - 0.01) * len(records) - 1e-9))

    # Freeze exact label-aware action assignments before starting GPU workers.
    policies = []
    for name, floor in [('oracle_drop_0pp', minimum_zero), ('oracle_drop_at_most_1pp', minimum_one_pp)]:
        choices, correct, total_k = exact_oracle(records, floor)
        policies.append({'name': name, 'kind': 'oracle', 'choices': choices.tolist(),
            'correct': correct, 'minimum_correct': floor, 'total_k': total_k,
            'mean_k': total_k / len(records),
            'route_counts': {str(k): int(np.sum(np.asarray(KS)[choices] == k)) for k in KS},
            'choices_by_global_id': {row['global_id']: int(action)
                for row, action in zip(records, choices)}})

    # Deterministic interleaving is shared across all arms and repeats.
    order = np.random.default_rng(SEED).permutation(len(records))
    records = [records[i] for i in order]
    for policy in policies:
        del policy['choices']

    baseline_rows = [row for row in records]
    policy_rows = [{'name': 'static_K12', 'kind': 'static', 'index': 0}]
    policy_rows.extend({k: v for k, v in policy.items() if k != 'choices_by_global_id'}
                       for policy in policies)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'private_inputs.jsonl').open('x') as stream:
        for row in baseline_rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    write(out / 'private_oracle_choices.json', {
        policy['name']: policy['choices_by_global_id'] for policy in policies})
    inputs_hash = sha256(out / 'private_inputs.jsonl')
    source_paths = [Path(__file__), ROOT / 'tools/route5_accuracy_labels_v2.py',
        ROOT / 'tools/route5_compact_resident_v1.py', ROOT / 'tools/route5_certified_cache_v1.py',
        ROOT / 'tools/budget_runtime_v3.py', ROOT / 'tools/prompt_fixed_core_v1.py',
        ROOT / 'tools/selective_residency_core_v1.py', ROOT / 'tools/adaptive_choice_core_v3.py',
        ROOT / 'tools/full_context_core_v1.py',
        ROOT / 'tools/full_context_experiment_v1.py', ROOT / 'tools/horizontal_quality_v3.py',
        ROOT / 'tools/stage1_benchmark_v2.py',
        LABELS / 'bank.json', LABELS / 'private_inputs.jsonl', LABELS / 'private_labels.jsonl',
        LABELS / 'verification.json']
    hashes = {str(path): sha256(path) for path in source_paths}
    config = {'out': str(out), 'model': bank['model'], 'routes': bank['routes'],
        'policies': policy_rows, 'repeats': 1 if probe else 3,
        'choices_path': str(out / 'private_oracle_choices.json'),
        'source_hashes': hashes, 'copied_input_sha256': inputs_hash,
        'probe': probe, 'records': len(records), 'gpu_count': 3, 'cpu_count': 32,
        'scope': 'Stage41 previously consumed development calibration only; no holdout access.',
        'oracle_definition': 'Per-question route assignments use observed correctness labels to maximize total K under an aggregate accuracy floor. This is an unattainable label-aware ceiling; oracle lookup time is excluded.',
        'timing_definition': 'Static K12 is physically pruned. Oracle arms keep all weights resident and use prebuilt compact layer views, with no learned-router embedding or prediction cost. Timed request includes fresh-cache full-choice scoring and layer dispatch.'}
    write(out / 'protocol.json', config)
    return config, hashes, baseline_correct


def worker(rank, cfg, inbox, messages):
    setup_worker(rank)
    from transformers import AutoModelForCausalLM
    out = Path(cfg['out'])
    records = read_lines(out / 'private_inputs.jsonl')[rank::3]
    choices = load(cfg['choices_path'])
    choice_maps = choices
    model = AutoModelForCausalLM.from_pretrained(cfg['model'], local_files_only=True,
        torch_dtype=torch.float16, attn_implementation='sdpa').eval().requires_grad_(False)
    runtime = Runtime(model, f'cuda:{rank}')
    device = runtime.device
    messages.put({'kind': 'ready', 'rank': rank})
    if inbox.get() != {'kind': 'run'}:
        raise ValueError('Unexpected worker barrier')
    trials = []
    policies = cfg['policies']
    with torch.inference_mode():
        for repeat in range(cfg['repeats']):
            shift = (rank + repeat) % len(policies)
            ordered = policies[shift:] + policies[:shift]
            for policy in ordered:
                runtime.empty()
                torch.cuda.synchronize(device)
                setup_tick = time.perf_counter()
                if policy['kind'] == 'static':
                    runtime.activate(cfg['routes'][policy['index']]['skips'], True)
                    compact = None
                else:
                    runtime.activate([], False)
                    compact = CompactResident(model, [route['skips'] for route in cfg['routes']])
                torch.cuda.synchronize(device)
                setup_seconds = time.perf_counter() - setup_tick
                torch.cuda.reset_peak_memory_stats(device)
                request_rows = []
                torch.cuda.synchronize(device)
                started = time.perf_counter()
                for row in records:
                    if policy['kind'] == 'static':
                        action = int(policy['index'])
                        result = cached_score(model, row, [], device)
                    else:
                        action = int(choice_maps[policy['name']][row['global_id']])
                        with compact.route(action):
                            result = cached_score(model, row, [], device)
                    actual = primary_values(row, result['scores'])
                    expected = row['routes'][action]
                    if not np.allclose(result['scores'], expected['scores'], rtol=0, atol=1e-6):
                        raise ValueError('Actual oracle replay scores differ from certified labels')
                    if int(actual['correct']) != int(expected['correct']):
                        raise ValueError('Actual oracle replay correctness differs from certified labels')
                    request_rows.append({'global_id': row['global_id'], 'k': int(expected['k']),
                        'action': action, 'correct': int(actual['correct']),
                        'peak_kv_bytes': int(result['peak_kv_bytes'])})
                torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - started
                trial = {'name': policy['name'], 'repeat': repeat, 'rank': rank,
                    'records': len(records), 'dataset_seconds': elapsed,
                    'setup_seconds': setup_seconds,
                    'accuracy': float(np.mean([r['correct'] for r in request_rows])),
                    'mean_k': float(np.mean([r['k'] for r in request_rows])),
                    'route_counts': {str(k): int(sum(r['k'] == k for r in request_rows)) for k in KS},
                    'peak_allocated_bytes': int(torch.cuda.max_memory_allocated(device)),
                    'peak_reserved_bytes': int(torch.cuda.max_memory_reserved(device)),
                    'requests': request_rows}
                write(out / f'private_trial_{rank}_{repeat}_{policy["name"]}.json', trial)
                trials.append({key: value for key, value in trial.items() if key != 'requests'})
                messages.put({'kind': 'progress', 'rank': rank, 'phase': 'stage43_oracle',
                    'policy': policy['name'], 'repeat': repeat, 'seconds': elapsed})
                del compact
    runtime.empty()
    allowed = resources()[rank * 10:(rank + 1) * 10]
    if sorted(os.sched_getaffinity(0)) != allowed or torch.get_num_threads() != 10:
        raise ValueError('Worker CPU affinity or thread limit differs from allocation')
    write(out / f'worker_{rank}.json', {'passed': True, 'rank': rank,
        'cpu_ids': allowed, 'threads': torch.get_num_threads(), 'trials': trials})
    messages.put({'kind': 'done', 'rank': rank})
    if inbox.get() is not None:
        raise ValueError('Unexpected trailing command')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--probe', action='store_true')
    ap.add_argument('--probe-run', type=Path)
    args = ap.parse_args()
    cpus = resources()
    pin_threads(cpus[30:32]); torch.set_num_threads(1); torch.set_num_interop_threads(1)
    out = Path(os.environ['NEUROBYPASS_RUN_DIR'])
    report_path = ROOT / f'analysis/STAGE43_ORACLE_CEILING_{time.strftime("%Y%m%d")}.zh-CN.md'
    if report_path.exists():
        raise ValueError('Refusing to overwrite an existing report: ' + str(report_path))
    if args.probe:
        cfg, hashes, baseline_correct = prepare(out, True)
    else:
        if args.probe_run is None or not load(args.probe_run / 'verification.json')['passed']:
            raise ValueError('Main run requires a passed probe')
        cfg, hashes, baseline_correct = prepare(out, False)
        probe_protocol = load(args.probe_run / 'protocol.json')
        if probe_protocol['source_hashes'] != hashes:
            raise ValueError('Probe source hashes differ from main')
    if args.probe_run:
        cfg['probe_run'] = str(args.probe_run)
    with Workers(worker, cfg) as workers:
        workers.receive(3, 'ready')
        workers.send_all({'kind': 'run'})
        workers.receive(3, 'done')

    if args.probe:
        write(out / 'verification.json', {'passed': True, 'probe': True,
            'actual_scores_match_all_certified_route_labels': True,
            'holdout_read': False, 'source_hashes': hashes})
        stamp('stage43_oracle_probe_complete', records=cfg['records'])
        return

    all_trials = []
    for rank in range(3):
        receipt = load(out / f'worker_{rank}.json')
        allowed = cpus[rank * 10:(rank + 1) * 10]
        if not receipt['passed'] or receipt['cpu_ids'] != allowed or receipt['threads'] != 10:
            raise ValueError('Worker failed')
        all_trials.extend(receipt['trials'])
    summaries = []
    for policy in cfg['policies']:
        selected = [trial for trial in all_trials if trial['name'] == policy['name']]
        if len(selected) != 9 or any(trial['records'] != 512 for trial in selected):
            raise ValueError('Incomplete repeated 3-GPU timing coverage')
        parallel = [max(t['dataset_seconds'] for t in selected if t['repeat'] == repeat)
                    for repeat in range(3)]
        serial = [sum(t['dataset_seconds'] for t in selected if t['repeat'] == repeat)
                  for repeat in range(3)]
        first_repeat = [t for t in selected if t['repeat'] == 0]
        correct = sum(int(round(t['accuracy'] * t['records'])) for t in first_repeat)
        route_counts = {str(k): sum(t['route_counts'][str(k)] for t in first_repeat) for k in KS}
        summaries.append({'name': policy['name'], 'records': cfg['records'],
            'correct': correct, 'accuracy': correct / cfg['records'],
            'delta_pp_vs_static_K12': None,
            'parallel_wall_seconds_median': float(np.median(parallel)),
            'parallel_wall_seconds_repeats': parallel,
            'serial_equivalent_seconds_median': float(np.median(serial)),
            'route_counts': route_counts,
            'mean_k': float(sum(t['mean_k'] * t['records'] for t in first_repeat) / cfg['records']),
            'setup_seconds_median_per_gpu': float(np.median([t['setup_seconds'] for t in selected])),
            'peak_allocated_bytes_max': max(t['peak_allocated_bytes'] for t in selected),
            'peak_reserved_bytes_max': max(t['peak_reserved_bytes'] for t in selected)})
    baseline = next(row for row in summaries if row['name'] == 'static_K12')
    for row in summaries:
        row['delta_pp_vs_static_K12'] = 100 * (row['accuracy'] - baseline['accuracy'])
        row['time_saving_vs_static_K12'] = 1 - row['parallel_wall_seconds_median'] / baseline['parallel_wall_seconds_median']
    if any(sha256(path) != digest for path, digest in hashes.items()):
        raise ValueError('Source or input changed during the run')
    result = {'passed': True, 'probe': False, 'policies': summaries,
        'gpu_indices': list(map(int, os.environ['CUDA_VISIBLE_DEVICES'].split(','))),
        'cpu_ids': cpus, 'scope': cfg['scope'], 'timing': cfg['timing_definition'],
        'holdout_read': False,
        'interpretation': 'Oracle results are an unattainable label-aware ceiling. They demonstrate the quality/computation frontier available in this candidate bank, not the performance of a deployable prompt router.'}
    write(out / 'summary.json', result)
    write(out / 'verification.json', {'passed': True, 'probe': False,
        'actual_scores_match_all_certified_route_labels': True,
        'all_records_timed_three_times': True, 'holdout_read': False,
        'source_hashes_unchanged': True})
    report = ['# Stage43：逐题 Oracle 动态剪枝上限实测', '',
        '使用 Stage41 已消费的 1,536 题开发校准集。Oracle 事先读取每题七个固定组合的正确性标签，以精确动态规划为每题选一个组合，在全体准确率约束下最大化平均 K。该分配看到了答案结果，无法部署；路由查询耗时按零计。', '',
        'Oracle 动态臂让全部模型权重常驻 GPU，并按题切换预建 compact 层视图。静态 K12 物理移除被剪层。计时覆盖实际选择题完整 KV cache 推理、评分和路由切换。模型初始化单列。三卡并行墙钟为主指标。', '',
        '| 方案 | 正确率 | 相对 K12 | 平均 K | 各档题数 K12/14/16/18/20/22/24 | 3 卡墙钟中位数 | 相对耗时变化 | 峰值显存 GiB |',
        '|---|---:|---:|---:|---|---:|---:|---:|']
    for row in summaries:
        counts = '/'.join(str(row['route_counts'][str(k)]) for k in KS)
        report.append(f"| {row['name']} | {row['accuracy']*100:.2f}% | {row['delta_pp_vs_static_K12']:+.2f} pp | {row['mean_k']:.2f} | {counts} | {row['parallel_wall_seconds_median']:.3f}s | {-row['time_saving_vs_static_K12']*100:+.2f}% | {row['peak_allocated_bytes_max']/1024**3:.2f} |")
    report += ['', '准确率与剪枝预算由已知标签离线选择，不能据此声称提示词路由已实现对应效果。若 Oracle 上限都无法形成有吸引力的速度—质量权衡，当前候选组合库的逐题互补性就不足；若上限理想但 Stage42 路由器落差大，研究重点应转为可观察特征和预测器。', '',
        f"运行目录：`runs/{out.name}`；程序：`tools/{Path(__file__).name}`。校准集已用于开发；未读取历史留出集。"]
    with report_path.open('x') as stream:
        stream.write('\n'.join(report) + '\n')
    stamp('stage43_oracle_runtime_complete', policies=summaries, report=str(report_path))


if __name__ == '__main__':
    main()
