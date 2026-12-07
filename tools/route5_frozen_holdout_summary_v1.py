"""Audit and report every pre-frozen Stage35 policy; never select a policy.

This module deliberately uses only NumPy and the standard library. All output
files are created exclusively, and inputs are never changed. The bootstrap is
paired by input, with timing repetitions kept separate from sample count.
"""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def stats(values):
    values = np.asarray(values, dtype=float)
    require(values.size > 0 and np.isfinite(values).all(), 'Invalid statistics input')
    return {'mean': float(values.mean()),
            'std': float(values.std(ddof=1)) if values.size > 1 else None,
            'min': float(values.min()), 'max': float(values.max())}


def paired_bootstrap(correct, reference, seed=350579, samples=10000):
    """Multinomial resampling of paired {-1,0,1} differences is IID bootstrap."""
    difference = np.asarray(correct, dtype=int) - np.asarray(reference, dtype=int)
    counts = np.array([(difference == value).sum() for value in (-1, 0, 1)])
    draws = np.random.default_rng(seed).multinomial(len(difference), counts / len(difference), samples)
    deltas = 100. * (draws[:, 2] - draws[:, 0]) / len(difference)
    return {'accuracy_delta_pp': float(100. * difference.mean()),
            'ci95_pp': np.quantile(deltas, [.025, .975]).tolist(),
            'samples': samples, 'seed': seed,
            'method': 'Paired input IID percentile bootstrap; descriptive, no multiplicity adjustment; timing repetitions are not independent accuracy samples'}


def policy_ids(raw):
    return [item['policy_id'] if isinstance(item, dict) else item for item in raw]


def summarize(out: Path, report: Path = None):
    out = Path(out)
    frozen_path = out / 'frozen_policies.json'
    input_path = out / 'private_ordered_inputs.jsonl'
    protocol = load(out / 'protocol.json')
    frozen = load(frozen_path)
    require(sha256(frozen_path) == protocol['frozen_policy_sha256'], 'Frozen policy hash changed')
    expected_hashes = protocol['input_sha256']
    if isinstance(expected_hashes, str):
        require(sha256(input_path) == expected_hashes, 'Ordered input hash changed')
    else:
        for raw_path, expected_hash in expected_hashes.items():
            path = Path(raw_path)
            path = path if path.is_absolute() else out / path
            require(sha256(path) == expected_hash, f'Input hash changed: {path}')
    inputs = read_rows(input_path)
    total = int(protocol['expected_records'])
    repeats = int(protocol['repeats'])
    require(total > 0 and repeats > 0 and len(inputs) == total, 'Input count differs from protocol')
    ids = [row['global_id'] for row in inputs]
    require(len(set(ids)) == total, 'Duplicate ordered input IDs')
    require(all(row.get('split') == 'holdout' for row in inputs), 'Unexpected input partition')
    by_id = dict(zip(ids, inputs))
    policies = {row['policy_id']: row for row in frozen['policies']}
    require(len(policies) == len(frozen['policies']), 'Duplicate frozen policy IDs')
    routes = {int(row['index']): row for row in frozen['routes']}
    require(len(routes) == 4, 'Expected exactly four frozen routes')
    expected = protocol['policies_by_rank']
    if isinstance(expected, list):
        expected = dict(enumerate(expected))
    expected = {int(rank): policy_ids(items) for rank, items in expected.items()}
    require(set(expected) == {0, 1}, 'Expected two worker ranks')
    groups = defaultdict(list)
    for rank, expected_ids in sorted(expected.items()):
        require(len(set(expected_ids)) == len(expected_ids), 'Duplicate assigned policy')
        require(all(pid in policies for pid in expected_ids), 'Unknown assigned policy')
        receipt = load(out / f'worker_{rank}.json')
        require(receipt['passed'], 'Worker receipt failed')
        require(sha256(out / f'private_trials_{rank}.jsonl') == receipt['trial_sha256'], 'Trial file changed')
        require(sha256(out / f'private_expected_routes_{rank}.json') == receipt['expected_routes_sha256'], 'Expected decisions changed')
        actions = load(out / f'private_expected_routes_{rank}.json')
        rows = read_rows(out / f'private_trials_{rank}.jsonl')
        require(len(rows) == repeats * len(expected_ids), f'Incomplete trial count for rank {rank}')
        found = set()
        for trial in rows:
            pid, repeat = trial['policy_id'], int(trial['repeat'])
            require(trial['rank'] == rank and pid in expected_ids, 'Unexpected rank/policy')
            require(0 <= repeat < repeats and (pid, repeat) not in found, 'Duplicate/invalid repetition')
            found.add((pid, repeat))
            policy = policies[pid]
            for key in ('arm', 'kind', 'reference_k'):
                require(trial[key] == policy[key], f'Frozen policy metadata changed: {pid}/{key}')
            dispatch = 'physical' if policy['kind'] == 'static' else policy['dispatch']
            require(trial['dispatch'] == dispatch, 'Dispatch metadata changed')
            requests = trial['requests']
            require(trial['records'] == total and [r['global_id'] for r in requests] == ids,
                    'Trial records or order differ from frozen inputs')
            for request in requests:
                index = int(request['route_index'])
                require(index == actions[pid][request['global_id']], 'Precomputed decision replay differs')
                require(index in routes and request['k'] == routes[index]['k'], 'Route index/K mismatch')
                if policy['kind'] == 'static':
                    require(index == policy['static_route_index'], 'Static policy changed route')
                require(request['correct'] in (0, 1), 'Nonbinary correctness')
                require(np.isfinite(np.asarray(request['scores'], dtype=float)).all(), 'Nonfinite scores')
                require(len(request['scores']) == len(by_id[request['global_id']]['sequence_ids']),
                        'Incomplete option scores')
                for key in ('route_seconds', 'request_seconds'):
                    require(np.isfinite(request[key]) and request[key] >= 0, 'Invalid request timing')
                require(request['route_seconds'] <= request['request_seconds'] + 1e-9,
                        'Routing duration exceeds request duration')
            correctness = np.asarray([r['correct'] for r in requests], dtype=int)
            mean_k = float(np.mean([r['k'] for r in requests]))
            counts = dict(Counter(str(r['k']) for r in requests))
            require(abs(float(trial['accuracy']) - float(correctness.mean())) < 1e-12, 'Accuracy aggregate mismatch')
            require(abs(float(trial['mean_k']) - mean_k) < 1e-12, 'Mean K aggregate mismatch')
            require(trial['route_counts'] == counts, 'Route count aggregate mismatch')
            route_seconds = sum(r['route_seconds'] for r in requests)
            require(abs(float(trial['routing_seconds']) - route_seconds) < 1e-6, 'Routing aggregate mismatch')
            for key in ('dataset_seconds', 'setup_seconds', 'peak_allocated_bytes'):
                require(np.isfinite(trial[key]) and trial[key] >= 0, f'Invalid {key}')
            require(trial['dataset_seconds'] > 0 and trial['peak_allocated_bytes'] > 0, 'Empty measurement')
            require(sum(r['request_seconds'] for r in requests) <= trial['dataset_seconds'] + 1e-4,
                    'Dataset duration shorter than summed requests')
            groups[(rank, pid)].append(trial)
        require(found == {(pid, repeat) for pid in expected_ids for repeat in range(repeats)}, 'Missing trials')

    summaries, correct_by_key = [], {}
    for (rank, pid), trials in sorted(groups.items()):
        trials.sort(key=lambda row: row['repeat'])
        first, policy = trials[0], policies[pid]
        fields = ('global_id', 'route_index', 'k', 'correct', 'scores')
        signature = [[r[key] for key in fields] for r in first['requests']]
        require(all([[r[key] for key in fields] for r in t['requests']] == signature for t in trials),
                f'Routes, scores or correctness changed across repeats: {rank}/{pid}')
        correct = np.asarray([r['correct'] for r in first['requests']], dtype=int)
        correct_by_key[(rank, pid)] = correct
        per_task = {}
        for task in sorted({row['task'] for row in inputs}):
            requests = [r for r in first['requests'] if by_id[r['global_id']]['task'] == task]
            per_task[task] = {'records': len(requests), 'accuracy_percent': float(100 * np.mean([r['correct'] for r in requests])),
                              'mean_k': float(np.mean([r['k'] for r in requests])),
                              'route_counts_by_k': dict(Counter(str(r['k']) for r in requests))}
        distinct = sorted(set(r['route_index'] for r in first['requests']))
        fallback = policy['kind'] == 'static' and policy['arm'] != 'physical_static'
        row = {key: first[key] for key in ('rank', 'policy_id', 'arm', 'kind', 'dispatch', 'records', 'reference_k')}
        row.update({'accuracy_percent': float(correct.mean() * 100), 'correct_count': int(correct.sum()),
                    'repeats': repeats, 'dataset_seconds': stats([t['dataset_seconds'] for t in trials]),
                    'setup_seconds': stats([t['setup_seconds'] for t in trials]),
                    'routing_seconds': stats([t['routing_seconds'] for t in trials]),
                    'routing_ms_per_request': stats([1000 * t['routing_seconds'] / total for t in trials]),
                    'peak_allocated_bytes': max(t['peak_allocated_bytes'] for t in trials),
                    'peak_allocated_gib': max(t['peak_allocated_bytes'] for t in trials) / 2**30,
                    'route_counts_by_k': first['route_counts'], 'mean_k': first['mean_k'],
                    'distinct_route_indices': distinct, 'real_dynamic_on_this_partition': len(distinct) > 1,
                    'static_fallback': fallback, 'router_constant_on_this_partition': policy['kind'] == 'router' and len(distinct) == 1,
                    'per_task': per_task})
        summaries.append(row)

    statics = {(row['rank'], row['reference_k']): row for row in summaries if row['arm'] == 'physical_static'}
    require(len(statics) == 8, 'Missing one of four statics on each GPU')
    for rank in expected:
        require({k for r, k in statics if r == rank} == {route['k'] for route in routes.values()}, 'Static K mismatch')
    for row in summaries:
        comparisons = []
        for k in sorted(route['k'] for route in routes.values()):
            base = statics[(row['rank'], k)]
            paired = paired_bootstrap(correct_by_key[(row['rank'], row['policy_id'])],
                                      correct_by_key[(base['rank'], base['policy_id'])])
            speedup = base['dataset_seconds']['mean'] / row['dataset_seconds']['mean']
            within = paired['accuracy_delta_pp'] >= -1.0 - 1e-10
            faster = speedup > 1.0
            comparisons.append({'static_policy_id': base['policy_id'], 'static_k': k,
                                'same_gpu_rank': row['rank'], **paired,
                                'time_change_percent': (1 / speedup - 1) * 100,
                                'speedup_ratio': speedup, 'lower_mean_walltime': faster,
                                'within_one_pp_point_estimate': within,
                                'prespecified_point_success': bool(faster and within and row['kind'] == 'router' and row['real_dynamic_on_this_partition']),
                                'ci95_lower_bound_within_one_pp': bool(paired['ci95_pp'][0] >= -1.0),
                                'statistical_noninferiority_claimed': False})
        row['same_gpu_comparisons'] = comparisons
        row['reference_comparison'] = next(c for c in comparisons if c['static_k'] == row['reference_k'])

    result = {'passed': True, 'records': total, 'repeats': repeats,
              'frozen_policy_sha256': sha256(frozen_path), 'ordered_input_sha256': sha256(input_path),
              'rows': summaries,
              'primary_rule': 'Prespecified references only: lower mean dataset walltime AND accuracy point difference >= -1 percentage point. This is point-estimate success, not statistically proven noninferiority.',
              'scope': 'Previously evaluated Stage33 holdout from the same training-source datasets; checkpoints fitted using train/calibration only, no new holdout selection. Not a new unseen benchmark.',
              'timing': 'Multiple-choice likelihood scoring including full-prompt embedding, router and execution. Setup excluded and separately reported. Not free-generation throughput.',
              'memory': 'Dynamic weights stay resident; no dynamic weight-memory saving claimed. Peak is torch allocated memory, not process/GPU reserved memory.',
              'statistics': 'Accuracy is in percent; changes and confidence intervals in percentage points. Runtime standard deviation is sample SD across repetitions. Bootstrap resamples inputs, not timing repeats; no multiplicity adjustment or statistical noninferiority claim.',
              'selection_after_results': False}
    verification = {'passed': True, 'complete_policy_repeat_coverage': True, 'ordered_inputs_identical': True,
                    'deterministic_routes_scores_correctness': True, 'trial_aggregates_recomputed': True,
                    'input_and_policy_hashes_checked': True, 'all_policies_and_all_same_gpu_statics_reported': True,
                    'no_policy_selected_or_tuned': True}
    if report is not None:
        report = Path(report)
        require(not report.exists(), 'Report already exists')
    require(not (out / 'summary.json').exists() and not (out / 'summary_verification.json').exists(), 'Summary already exists')
    save(out / 'summary.json', result)
    save(out / 'summary_verification.json', verification)
    if report is not None:
        lines = ['# Stage35 冻结轻量策略的留出重测', '',
                 f'每策略 {total} 题，重复计时 {repeats} 次。报告所有预先冻结策略；未依据本次结果选择模型或调整参数。', '',
                 '**范围：此处复用已在 Stage33 评测过的同源留出分区，不是新任务或全新未见测试集。模型及策略只使用训练/校准分区拟合与选择。**', '',
                 '主判据预先固定：相对指定静态参考，总用时均值更低且准确率点估计最多下降 1 个百分点。满足该判据只表示点估计达标，不等同于统计上证明非劣。所有策略另与同 GPU 的四个静态方案比较，完整结果见 summary.json。', '',
                 '| 策略 | GPU rank | 实际行为 | 准确率 % | 用时均值 ± SD /秒 | 参考 K | 准确率差 /pp（95% CI） | 耗时变化 | 平均剪层 | 点估计达标 |',
                 '|---|---:|---|---:|---:|---:|---:|---:|---:|---|']
        for row in sorted(summaries, key=lambda r: (r['rank'], r['arm'] != 'physical_static', r['reference_k'], r['policy_id'])):
            comp = row['reference_comparison']; timing = row['dataset_seconds']
            behavior = ('物理静态' if row['arm'] == 'physical_static' else '静态回退' if row['static_fallback']
                        else '动态多组合' if row['real_dynamic_on_this_partition'] else '路由器输出单一组合')
            spread = f'{timing["std"]:.3f}' if timing['std'] is not None else '—'
            ci = comp['ci95_pp']
            success = '—' if row['kind'] == 'static' else '是' if comp['prespecified_point_success'] else '否'
            lines.append(f'| {row["policy_id"]} | {row["rank"]} | {behavior} | {row["accuracy_percent"]:.2f} | '
                         f'{timing["mean"]:.3f} ± {spread} | {row["reference_k"]} | '
                         f'{comp["accuracy_delta_pp"]:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] | '
                         f'{comp["time_change_percent"]:+.2f}% | {row["mean_k"]:.3f} | {success} |')
        lines += ['', '准确率差为正表示优于参考；耗时变化为负表示更快。置信区间为逐题配对 bootstrap（10,000 次），没有多重比较校正；计时重复不扩大准确率样本量。', '',
                  '| 策略 | GPU rank | 路由均值 ms/题 | 峰值 allocated GiB | 初始化均值/秒 | 各剪层次数 |',
                  '|---|---:|---:|---:|---:|---|']
        for row in summaries:
            counts = ', '.join(f'K{k}: {n}' for k, n in sorted(row['route_counts_by_k'].items(), key=lambda item: int(item[0])))
            lines.append(f'| {row["policy_id"]} | {row["rank"]} | {row["routing_ms_per_request"]["mean"]:.3f} | '
                         f'{row["peak_allocated_gib"]:.3f} | {row["setup_seconds"]["mean"]:.3f} | {counts} |')
        lines += ['', '初始化时间单列，不计入数据集计时。路由计时含该实现记录的选择步骤；紧凑分发开销纳入总用时，但可能不全部落在 route_seconds 字段内。', '',
                  '本实验是选择题似然评分，不是自由生成吞吐测试。动态模型参数常驻，未声称减少权重显存；峰值显存为 PyTorch allocated，不是整进程或 GPU 总占用。', '',
                  '逐任务准确率、剪层次数与全部同卡静态比较保存在 summary.json。静态回退的微小计时差异不视为动态收益。']
        with report.open('x') as stream:
            stream.write('\n'.join(lines) + '\n')
    return result
