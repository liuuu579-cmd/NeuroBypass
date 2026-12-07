"""Audit all frozen Stage37 policies without fitting or selecting a policy.

NumPy and the standard library suffice. Inputs are immutable and outputs are
created exclusively. Correctness is reconstructed from the original option
scores; dynamic execution is checked against the same worker's physical routes.
"""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f'Duplicate JSON key: {key}')
        result[key] = value
    return result


def load(path):
    return json.loads(Path(path).read_text(), object_pairs_hook=unique_object)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path):
    with Path(path).open() as stream:
        return [json.loads(line, object_pairs_hook=unique_object)
                for line in stream if line.strip()]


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


def paired_bootstrap(correct, reference, seed=370579, samples=10000):
    """Paired input IID bootstrap using the counts of {-1, 0, 1} changes."""
    difference = np.asarray(correct, dtype=int) - np.asarray(reference, dtype=int)
    counts = np.array([(difference == value).sum() for value in (-1, 0, 1)])
    draws = np.random.default_rng(seed).multinomial(
        len(difference), counts / len(difference), samples)
    deltas = 100. * (draws[:, 2] - draws[:, 0]) / len(difference)
    return {'accuracy_delta_pp': float(100. * difference.mean()),
            'ci95_pp': np.quantile(deltas, [.025, .975]).tolist(),
            'samples': samples, 'seed': seed,
            'method': 'Paired input IID percentile bootstrap; descriptive, no multiplicity adjustment; timing repetitions are not independent accuracy samples'}


def correctness(record, raw_scores):
    values = np.asarray(raw_scores, dtype=np.float64)
    require(values.ndim == 1 and len(values) == len(record['sequence_ids']),
            'Incomplete option scores')
    require(np.isfinite(values).all(), 'Nonfinite scores')
    if record['task'] != 'winogrande':
        values = values / np.asarray(record['normalization_lengths'], dtype=np.float64)
    return int(int(values.argmax()) == int(record['gold']))


def close_scores(left, right, context):
    require(len(left) == len(right)
            and np.allclose(left, right, atol=1e-6, rtol=0), context)


def summarize(out: Path, report: Path = None):
    out = Path(out)
    frozen_path = out / 'frozen_policies.json'
    input_path = out / 'private_ordered_inputs.jsonl'
    protocol = load(out / 'protocol.json')
    frozen = load(frozen_path)
    require(sha256(frozen_path) == protocol['frozen_policy_sha256'], 'Frozen policy hash changed')
    require(sha256(input_path) == protocol['input_sha256'], 'Ordered input hash changed')
    source_hash = protocol['source_policy_sha256']
    require(isinstance(source_hash, str) and len(source_hash) == 64
            and all(c in '0123456789abcdef' for c in source_hash), 'Invalid source policy hash')
    partition = protocol['partition']
    require(partition in ('train', 'holdout'), 'Unexpected protocol partition')
    inputs = read_rows(input_path)
    total, repeats = int(protocol['expected_records']), int(protocol['repeats'])
    require(total > 0 and repeats > 0 and len(inputs) == total, 'Input count differs from protocol')
    ids = [row['global_id'] for row in inputs]
    require(all(isinstance(gid, str) for gid in ids) and len(set(ids)) == total,
            'Duplicate or invalid ordered input IDs')
    require(all(row.get('split') == partition for row in inputs), 'Unexpected input partition')
    for record in inputs:
        require(record['task'] in ('piqa', 'hellaswag', 'winogrande'), 'Unknown task scoring rule')
        options = len(record['sequence_ids'])
        lengths = np.asarray(record['normalization_lengths'], dtype=np.float64)
        require(options >= 2 and lengths.shape == (options,)
                and np.isfinite(lengths).all() and (lengths > 0).all(),
                'Invalid option normalization lengths')
        require(0 <= int(record['gold']) < options, 'Gold index out of bounds')
    by_id = dict(zip(ids, inputs))
    policies = {row['policy_id']: row for row in frozen['policies']}
    require(len(policies) == len(frozen['policies']), 'Duplicate frozen policy IDs')
    routes = {int(row['index']): row for row in frozen['routes']}
    require(len(routes) == len(frozen['routes']) == 4 and set(routes) == set(range(4)),
            'Expected four indexed frozen routes')
    require({route['k'] for route in routes.values()} == {12, 16, 20, 24}, 'Unexpected frozen K values')
    for route in routes.values():
        require(len(route['skips']) == len(set(route['skips'])) == route['k'], 'Invalid frozen skip set')
    expected = {int(rank): [p['policy_id'] if isinstance(p, dict) else p for p in items]
                for rank, items in protocol['policies_by_rank'].items()}
    require(set(expected) == {0, 1, 2, 3}, 'Expected four worker ranks')
    groups = defaultdict(list)
    worker_hashes = {}
    for rank, assigned in sorted(expected.items()):
        require(len(set(assigned)) == len(assigned) == 6, 'Expected six unique assigned policies')
        require(all(pid in policies for pid in assigned), 'Unknown assigned policy')
        static_ids = [pid for pid in assigned if policies[pid]['arm'] == 'physical_static']
        learned_ids = [pid for pid in assigned if policies[pid]['arm'] != 'physical_static']
        require(len(static_ids) == 4 and len(learned_ids) == 2, 'Expected four statics and two operating points')
        require({policies[pid]['reference_k'] for pid in learned_ids} == {12, 16},
                'Missing frozen K12/K16 operating point')
        require(len({policies[pid]['arm'] for pid in learned_ids}) == 1
                and len({policies[pid]['train_records'] for pid in learned_ids}) == 1,
                'A worker must evaluate one model and training size')
        receipt = load(out / f'worker_{rank}.json')
        require(receipt['passed'] is True, 'Worker receipt failed')
        trial_path = out / f'private_trials_{rank}.jsonl'
        action_path = out / f'private_expected_routes_{rank}.json'
        require(sha256(trial_path) == receipt['trial_sha256'], 'Trial file changed')
        require(sha256(action_path) == receipt['expected_routes_sha256'], 'Expected decisions changed')
        worker_hashes[str(rank)] = {'trial_sha256': receipt['trial_sha256'],
                                   'expected_routes_sha256': receipt['expected_routes_sha256']}
        actions = load(action_path)
        require(set(actions) == set(assigned), 'Incomplete expected policy decisions')
        require(all(set(actions[pid]) == set(ids) for pid in assigned), 'Incomplete expected input decisions')
        rows = read_rows(trial_path)
        require(len(rows) == repeats * len(assigned), f'Incomplete trial count for rank {rank}')
        found = set()
        for trial in rows:
            pid, repeat = trial['policy_id'], int(trial['repeat'])
            require(trial['rank'] == rank and pid in assigned, 'Unexpected rank/policy')
            require(0 <= repeat < repeats and (pid, repeat) not in found, 'Duplicate/invalid repetition')
            found.add((pid, repeat))
            policy = policies[pid]
            require(policy['kind'] in ('router', 'static'), 'Unknown policy kind')
            for key in ('arm', 'kind', 'reference_k', 'reference_route_index'):
                require(trial[key] == policy[key], f'Frozen policy metadata changed: {pid}/{key}')
            require(policy['reference_route_index'] in routes
                    and routes[policy['reference_route_index']]['k'] == policy['reference_k'],
                    'Invalid reference route metadata')
            dispatch = 'physical' if policy['kind'] == 'static' else policy['dispatch']
            require(trial['dispatch'] == dispatch, 'Dispatch metadata changed')
            if policy['arm'] == 'physical_static':
                require(policy['kind'] == 'static'
                        and policy['static_route_index'] == policy['reference_route_index'],
                        'Physical static reference changed')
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
                require(request['correct'] == correctness(by_id[request['global_id']], request['scores']),
                        'Correctness differs from original task scoring rule')
                for key in ('route_seconds', 'request_seconds'):
                    require(np.isfinite(request[key]) and request[key] >= 0, 'Invalid request timing')
                require(request['route_seconds'] <= request['request_seconds'] + 1e-9,
                        'Routing duration exceeds request duration')
            correct = np.asarray([r['correct'] for r in requests], dtype=int)
            mean_k = float(np.mean([r['k'] for r in requests]))
            counts = dict(Counter(str(r['k']) for r in requests))
            require(abs(float(trial['accuracy']) - float(correct.mean())) < 1e-12, 'Accuracy aggregate mismatch')
            require(abs(float(trial['mean_k']) - mean_k) < 1e-12, 'Mean K aggregate mismatch')
            require(trial['route_counts'] == counts, 'Route count aggregate mismatch')
            require(abs(float(trial['routing_seconds']) - sum(r['route_seconds'] for r in requests)) < 1e-6,
                    'Routing aggregate mismatch')
            for key in ('dataset_seconds', 'setup_seconds', 'peak_allocated_bytes'):
                require(np.isfinite(trial[key]) and trial[key] >= 0, f'Invalid {key}')
            require(trial['dataset_seconds'] > 0 and trial['peak_allocated_bytes'] > 0, 'Empty measurement')
            require(sum(r['request_seconds'] for r in requests) <= trial['dataset_seconds'] + 1e-4,
                    'Dataset duration shorter than summed requests')
            groups[(rank, pid)].append(trial)
        require(found == {(pid, repeat) for pid in assigned for repeat in range(repeats)}, 'Missing trials')

    summaries, correct_by_key, first_by_key = [], {}, {}
    for (rank, pid), trials in sorted(groups.items()):
        trials.sort(key=lambda row: row['repeat'])
        first, policy = trials[0], policies[pid]
        fields = ('global_id', 'route_index', 'k', 'correct', 'scores')
        signature = [[r[key] for key in fields] for r in first['requests']]
        require(all([[r[key] for key in fields] for r in t['requests']] == signature for t in trials),
                f'Routes, scores or correctness changed across repeats: {rank}/{pid}')
        correct = np.asarray([r['correct'] for r in first['requests']], dtype=int)
        correct_by_key[(rank, pid)] = correct
        first_by_key[(rank, pid)] = first
        per_task = {}
        for task in sorted({row['task'] for row in inputs}):
            requests = [r for r in first['requests'] if by_id[r['global_id']]['task'] == task]
            per_task[task] = {'records': len(requests),
                              'correct_count': sum(r['correct'] for r in requests),
                              'accuracy_percent': float(100 * np.mean([r['correct'] for r in requests])),
                              'mean_k': float(np.mean([r['k'] for r in requests])),
                              'route_counts_by_k': dict(Counter(str(r['k']) for r in requests))}
        distinct = sorted(set(r['route_index'] for r in first['requests']))
        fallback = policy['kind'] == 'static' and policy['arm'] != 'physical_static'
        row = {key: first[key] for key in ('rank', 'policy_id', 'arm', 'kind', 'dispatch', 'records', 'reference_k')}
        row.update({'train_records': policy.get('train_records'),
                    'accuracy_percent': float(correct.mean() * 100), 'correct_count': int(correct.sum()),
                    'repeats': repeats, 'dataset_seconds': stats([t['dataset_seconds'] for t in trials]),
                    'setup_seconds': stats([t['setup_seconds'] for t in trials]),
                    'routing_seconds': stats([t['routing_seconds'] for t in trials]),
                    'routing_ms_per_request': stats([1000 * t['routing_seconds'] / total for t in trials]),
                    'peak_allocated_bytes': max(t['peak_allocated_bytes'] for t in trials),
                    'peak_allocated_gib': max(t['peak_allocated_bytes'] for t in trials) / 2**30,
                    'route_counts_by_k': first['route_counts'], 'mean_k': first['mean_k'],
                    'distinct_route_indices': distinct,
                    'real_dynamic_on_this_partition': policy['kind'] == 'router' and len(distinct) > 1,
                    'static_fallback': fallback,
                    'router_constant_on_this_partition': policy['kind'] == 'router' and len(distinct) == 1,
                    'per_task': per_task})
        summaries.append(row)

    statics = {(row['rank'], row['reference_k']): row for row in summaries if row['arm'] == 'physical_static'}
    require(len(statics) == 16, 'Missing one of four statics on each GPU')
    for rank in expected:
        require({k for r, k in statics if r == rank} == {route['k'] for route in routes.values()}, 'Static K mismatch')
    # These checks are independent of router probabilities, training labels, and
    # worker correctness flags. Each physical model provides a measured reference.
    for k in sorted(route['k'] for route in routes.values()):
        baseline = first_by_key[(0, statics[(0, k)]['policy_id'])]['requests']
        for rank in sorted(expected):
            actual = first_by_key[(rank, statics[(rank, k)]['policy_id'])]['requests']
            for left, right in zip(baseline, actual):
                close_scores(left['scores'], right['scores'], 'Physical static scores differ across GPUs')
                require(left['correct'] == right['correct'], 'Physical static correctness differs across GPUs')
    for row in summaries:
        rank, pid = row['rank'], row['policy_id']
        for position, request in enumerate(first_by_key[(rank, pid)]['requests']):
            static = statics[(rank, request['k'])]
            reference = first_by_key[(rank, static['policy_id'])]['requests'][position]
            close_scores(request['scores'], reference['scores'], 'Selected-route scores differ from same-GPU physical static')
            require(request['correct'] == reference['correct'], 'Selected-route correctness differs from same-GPU physical static')

    for row in summaries:
        comparisons = []
        for k in sorted(route['k'] for route in routes.values()):
            base = statics[(row['rank'], k)]
            paired = paired_bootstrap(correct_by_key[(row['rank'], row['policy_id'])],
                                      correct_by_key[(base['rank'], base['policy_id'])])
            speedup = base['dataset_seconds']['mean'] / row['dataset_seconds']['mean']
            within = paired['accuracy_delta_pp'] >= -1.0 - 1e-10
            faster = speedup > 1.0
            is_primary = row['arm'] != 'physical_static' and k == row['reference_k'] and k in (12, 16)
            comparison = {'static_policy_id': base['policy_id'], 'static_k': k,
                          'same_gpu_rank': row['rank'], **paired,
                          'time_change_percent': (1 / speedup - 1) * 100,
                          'speedup_ratio': speedup, 'lower_mean_walltime': faster,
                          'within_one_pp_point_estimate': within,
                          'is_prespecified_reference': is_primary,
                          'comparison_role': 'prespecified_reference' if is_primary else 'descriptive',
                          'ci95_lower_bound_within_one_pp': bool(paired['ci95_pp'][0] >= -1.0),
                          'statistical_noninferiority_claimed': False}
            if is_primary:
                comparison['prespecified_point_success'] = bool(
                    faster and within and row['real_dynamic_on_this_partition'])
            comparisons.append(comparison)
        row['same_gpu_comparisons'] = comparisons
        row['reference_comparison'] = next(c for c in comparisons if c['static_k'] == row['reference_k'])
        row['prespecified_point_success'] = row['reference_comparison'].get('prespecified_point_success', False)

    scope = ('New Stage36 train-source holdout, frozen before its evaluation and excluded from fitting and calibration. '
             'This is a held-out partition of the training-source datasets, not a public benchmark test split.'
             if partition == 'holdout' else
             'Engineering probe on Stage36 training inputs only; no held-out accuracy claim.')
    result = {'passed': True, 'records': total, 'repeats': repeats, 'partition': partition,
              'frozen_policy_sha256': sha256(frozen_path), 'ordered_input_sha256': sha256(input_path),
              'source_policy_sha256': source_hash, 'worker_hashes': worker_hashes, 'rows': summaries,
              'primary_rule': 'Only each learned operating point\'s frozen K12/K16 reference is prespecified: lower mean dataset walltime AND accuracy point difference >= -1 percentage point, with actual input-dependent route variation. Static fallbacks do not count as dynamic success. This is not statistically proven noninferiority.',
              'scope': scope,
              'timing': 'Multiple-choice likelihood scoring including full-prompt embedding, router and execution. Setup excluded and separately reported. Not free-generation throughput.',
              'memory': 'Dynamic weights stay resident; no dynamic weight-memory saving claimed. Peak is torch allocated memory, not process/GPU reserved memory.',
              'statistics': 'Accuracy is in percent; changes and confidence intervals in percentage points. Runtime standard deviation is sample SD across repetitions. Bootstrap resamples inputs, not timing repeats; no multiplicity adjustment or statistical noninferiority claim.',
              'selection_after_results': False}
    verification = {'passed': True, 'complete_policy_repeat_coverage': True, 'ordered_inputs_identical': True,
                    'deterministic_routes_scores_correctness': True, 'trial_aggregates_recomputed': True,
                    'correctness_recomputed_from_original_task_rules': True,
                    'physical_static_scores_match_across_gpus_atol_1e_6': True,
                    'selected_route_scores_match_same_gpu_physical_static_atol_1e_6': True,
                    'input_policy_trial_decision_hashes_checked': True,
                    'all_policies_and_all_same_gpu_statics_reported': True,
                    'no_policy_selected_or_tuned': True}
    if report is not None:
        report = Path(report)
        require(not report.exists(), 'Report already exists')
    require(not (out / 'summary.json').exists() and not (out / 'summary_verification.json').exists(),
            'Summary already exists')
    save(out / 'summary.json', result)
    save(out / 'summary_verification.json', verification)
    if report is not None:
        lines = ['# Stage37 扩数据模型的冻结策略评测', '',
                 f'分区：{partition}；每策略 {total} 题，重复计时 {repeats} 次。完整报告四个模型的两个冻结操作点及同卡四个物理静态参考，未依据评测结果选模型或调参。', '',
                 ('**范围：Stage36 新留出的同源训练数据分区，不参与拟合与校准；不是公开基准测试集，也不是跨数据集泛化测评。**'
                  if partition == 'holdout' else '**范围：训练题工程验证，仅检查执行与汇总链路，不用于宣称留出集效果。**'), '',
                 '预设主判据：相对各策略指定的 K12/K16 静态参考，总用时均值更低且准确率点估计最多下降 1 个百分点，并实际使用多个路由组合。达标不等于统计上证明非劣。其他静态比较仅作描述；静态回退不计为动态收益。', '',
                 '| 策略 | GPU rank | 训练题数 | 实际行为 | 准确率 % | 用时均值 ± SD /秒 | 参考 K | 准确率差 /pp（95% CI） | 耗时变化 | 平均剪层 | 点估计达标 |',
                 '|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|']
        for row in sorted(summaries, key=lambda r: (r['rank'], r['arm'] != 'physical_static', r['reference_k'], r['policy_id'])):
            comp, timing = row['reference_comparison'], row['dataset_seconds']
            behavior = ('物理静态' if row['arm'] == 'physical_static' else '静态回退' if row['static_fallback']
                        else '动态多组合' if row['real_dynamic_on_this_partition'] else '路由器输出单一组合')
            spread = f'{timing["std"]:.3f}' if timing['std'] is not None else '—'
            ci = comp['ci95_pp']
            success = '—' if row['kind'] == 'static' else '是' if row['prespecified_point_success'] else '否'
            train_records = row['train_records'] if row['arm'] != 'physical_static' else '—'
            lines.append(f'| {row["policy_id"]} | {row["rank"]} | {train_records} | {behavior} | {row["accuracy_percent"]:.2f} | '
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
        lines += ['', '初始化时间单列，不计入数据集计时。路由计时包括实现记录的选择步骤；分发开销包含在总用时中，但可能不全部计入 route_seconds。', '',
                  '四张卡的同组合静态分数已交叉核验，动态输出也与同卡被选中的静态组合核验；允许的分数绝对误差为 1e-6，正确性必须完全相同。', '',
                  '这是选择题似然评分，不是自由生成吞吐测试。动态模型参数常驻，未声称减少权重显存；峰值为 PyTorch allocated，不是整进程或 GPU 总占用。', '',
                  '逐任务准确率、剪层次数与全部同卡静态比较保存在 summary.json。其他参考上的描述性优势不代替预设判据，静态回退的计时波动不视为动态收益。']
        with report.open('x') as stream:
            stream.write('\n'.join(lines) + '\n')
    return result
