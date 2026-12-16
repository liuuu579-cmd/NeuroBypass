"""Verify and summarize the completed Stage43 oracle GPU timing artifacts."""
import json
from pathlib import Path
import statistics
import sys

from stage1_benchmark_v2 import sha256


ROOT = Path(__file__).resolve().parents[1]
KS = [12, 14, 16, 18, 20, 22, 24]


def read(path):
    return json.loads(Path(path).read_text())


def main(run_dir):
    out = Path(run_dir).resolve()
    protocol = read(out / 'protocol.json')
    allocation = read(out / 'allocation.json')
    if protocol['records'] != 1536 or protocol['gpu_count'] != 3 or protocol['cpu_count'] != 32:
        raise ValueError('Unexpected Stage43 main-run scope or resource plan')
    if allocation['gpu_indices'] != [3, 4, 5] or allocation['cpu_count'] != 32:
        raise ValueError('Run allocation does not match the recorded 3-GPU/32-CPU plan')
    if read(out / 'status.json').get('state') != 'failed':
        raise ValueError('This postprocessor is only for the preserved post-summary failure run')
    for path, digest in protocol['source_hashes'].items():
        if sha256(path) != digest:
            raise ValueError('A frozen source/input changed: ' + path)
    if sha256(out / 'private_inputs.jsonl') != protocol['copied_input_sha256']:
        raise ValueError('Copied calibration input changed')

    inputs = [json.loads(line) for line in (out / 'private_inputs.jsonl').open()]
    if len(inputs) != 1536 or any(row['split'] != 'calibration' for row in inputs):
        raise ValueError('Run rows are not exactly the development calibration split')
    input_map = {row['global_id']: row for row in inputs}
    choices = read(out / 'private_oracle_choices.json')
    policies = {row['name']: row for row in protocol['policies']}
    policy_names = ['static_K12', 'oracle_drop_0pp', 'oracle_drop_at_most_1pp']
    if set(policies) != set(policy_names) or set(choices) != set(policy_names[1:]):
        raise ValueError('Policy set differs from frozen protocol')

    # Check that the offline assignments satisfy the stated exact label bounds.
    baseline_correct = sum(int(row['routes'][0]['correct']) for row in inputs)
    expected_metadata = {}
    for name in policy_names[1:]:
        choice_map = choices[name]
        if set(choice_map) != set(input_map):
            raise ValueError(name + ': assignment coverage differs from inputs')
        correct = sum(int(row['routes'][int(choice_map[key])]['correct']) for key, row in input_map.items())
        total_k = sum(int(row['routes'][int(choice_map[key])]['k']) for key, row in input_map.items())
        counts = {str(k): sum(int(input_map[key]['routes'][int(choice_map[key])]['k']) == k for key in input_map) for k in KS}
        meta = policies[name]
        if correct != meta['correct'] or total_k != meta['total_k'] or counts != meta['route_counts']:
            raise ValueError(name + ': frozen oracle assignment metadata mismatch')
        if correct < meta['minimum_correct']:
            raise ValueError(name + ': assignment violates accuracy floor')
        expected_metadata[name] = {'correct': correct, 'total_k': total_k, 'route_counts': counts}

    all_trials = []
    for rank in range(3):
        receipt = read(out / f'worker_{rank}.json')
        allowed = allocation['cpu_ids'][rank * 10:(rank + 1) * 10]
        if not receipt['passed'] or receipt['rank'] != rank or receipt['cpu_ids'] != allowed or receipt['threads'] != 10:
            raise ValueError(f'Worker {rank} resource receipt failed')
        if len(receipt['trials']) != 9:
            raise ValueError(f'Worker {rank} did not complete nine policy repeats')
        all_trials.extend(receipt['trials'])

    for rank in range(3):
        for repeat in range(3):
            for name in policy_names:
                path = out / f'private_trial_{rank}_{repeat}_{name}.json'
                trial = read(path)
                if (trial['rank'], trial['repeat'], trial['name'], trial['records']) != (rank, repeat, name, 512):
                    raise ValueError('Trial identity or coverage mismatch: ' + path.name)
                if len(trial['requests']) != 512:
                    raise ValueError('Incomplete request list: ' + path.name)
                seen = set()
                counted = {str(k): 0 for k in KS}
                correctness = 0
                for row in trial['requests']:
                    key = row['global_id']
                    if key in seen or key not in input_map:
                        raise ValueError('Duplicate or unknown request identity')
                    seen.add(key)
                    source = input_map[key]
                    action = 0 if name == 'static_K12' else int(choices[name][key])
                    reference = source['routes'][action]
                    if row['action'] != action or row['k'] != reference['k'] or row['correct'] != reference['correct']:
                        raise ValueError('Timed choice/correctness differs from frozen labels')
                    counted[str(row['k'])] += 1
                    correctness += row['correct']
                if len(seen) != 512 or counted != trial['route_counts']:
                    raise ValueError('Trial request coverage or route histogram mismatch')
                if abs(trial['accuracy'] - correctness / 512) > 1e-12:
                    raise ValueError('Trial accuracy differs from request records')

    summaries = []
    for name in policy_names:
        selected = [trial for trial in all_trials if trial['name'] == name]
        if len(selected) != 9:
            raise ValueError(name + ': incomplete repeated timing')
        parallel = [max(t['dataset_seconds'] for t in selected if t['repeat'] == repeat)
                    for repeat in range(3)]
        serial = [sum(t['dataset_seconds'] for t in selected if t['repeat'] == repeat)
                  for repeat in range(3)]
        first = [trial for trial in selected if trial['repeat'] == 0]
        correct = sum(int(round(t['accuracy'] * t['records'])) for t in first)
        route_counts = {str(k): sum(t['route_counts'][str(k)] for t in first) for k in KS}
        accuracy = correct / 1536
        mean_k = sum(t['mean_k'] * t['records'] for t in first) / 1536
        summaries.append({'name': name, 'records': 1536, 'correct': correct, 'accuracy': accuracy,
            'delta_pp_vs_static_K12': None,
            'parallel_wall_seconds_median': statistics.median(parallel),
            'parallel_wall_seconds_repeats': parallel,
            'serial_equivalent_seconds_median': statistics.median(serial),
            'route_counts': route_counts, 'mean_k': mean_k,
            'setup_seconds_median_per_gpu': statistics.median(t['setup_seconds'] for t in selected),
            'peak_allocated_bytes_max': max(t['peak_allocated_bytes'] for t in selected),
            'peak_reserved_bytes_max': max(t['peak_reserved_bytes'] for t in selected)})
        expected = baseline_correct if name == 'static_K12' else expected_metadata[name]['correct']
        if correct != expected:
            raise ValueError(name + ': timed accuracy differs from frozen expected labels')
    baseline = summaries[0]
    for row in summaries:
        row['delta_pp_vs_static_K12'] = 100 * (row['accuracy'] - baseline['accuracy'])
        row['time_saving_vs_static_K12'] = 1 - row['parallel_wall_seconds_median'] / baseline['parallel_wall_seconds_median']

    summary = {'passed': True, 'probe': False, 'policies': summaries,
        'gpu_indices': allocation['gpu_indices'], 'cpu_ids': allocation['cpu_ids'],
        'scope': protocol['scope'], 'timing': protocol['timing_definition'],
        'holdout_read': False,
        'launcher_status_note': 'GPU workers and all raw trials completed. The original launcher process exited nonzero only while parsing CUDA_VISIBLE_DEVICES UUIDs as integers in its final summary step; this CPU postprocessor audited and summarized the preserved outputs.',
        'interpretation': 'Oracle results are an unattainable label-aware ceiling, not a deployable prompt-router result.'}
    with (out / 'summary.json').open('x') as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False); stream.write('\n')
    receipt = {'passed': True, 'gpu_workers_completed': True,
        'all_27_trials_audited': True, 'all_4608_timed_request_records_audited': True,
        'certified_route_labels_replayed': True, 'source_hashes_unchanged': True,
        'exact_oracle_floors_verified': True, 'holdout_read': False,
        'summarizer': str(Path(__file__).resolve()), 'summarizer_sha256': sha256(__file__)}
    with (out / 'postprocess_receipt.json').open('x') as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2); stream.write('\n')
    report_path = ROOT / 'analysis/STAGE43_ORACLE_CEILING_20261216.zh-CN.md'
    if report_path.exists():
        raise ValueError('Refusing to overwrite existing report: ' + str(report_path))
    report = ['# Stage43：逐题 Oracle 动态剪枝上限实测', '',
        '使用 Stage41 已消费的 1,536 题开发校准集。Oracle 事先读取每题七个固定组合的正确性标签，用精确动态规划为每题选一个组合，在全体准确率约束下最大化平均 K。该分配知道逐题答案结果，无法部署；路由查询耗时按零计。', '',
        'Oracle 动态臂让全部模型权重常驻 GPU，并按题切换预建 compact 层视图。静态 K12 物理移除被剪层。计时覆盖完整选择题 KV cache 推理、评分和层路由切换；不包括模型加载。三卡并行墙钟为主指标，GPU3/4/5 配 32 个 CPU 核心。', '',
        '| 方案 | 正确率 | 相对 K12 | 平均 K | 各档题数 K12/14/16/18/20/22/24 | 3 卡墙钟中位数 | 相对耗时变化 | 峰值显存 GiB |',
        '|---|---:|---:|---:|---|---:|---:|---:|']
    for row in summaries:
        counts = '/'.join(str(row['route_counts'][str(k)]) for k in KS)
        report.append(f"| {row['name']} | {row['accuracy']*100:.2f}% | {row['delta_pp_vs_static_K12']:+.2f} pp | {row['mean_k']:.2f} | {counts} | {row['parallel_wall_seconds_median']:.3f}s | {-row['time_saving_vs_static_K12']*100:+.2f}% | {row['peak_allocated_bytes_max']/1024**3:.2f} |")
    report += ['', '这批开发校准集上的逐题 Oracle 上限可以回答候选库是否存在“质量保持并剪更多层”的组合空间；它不能证明提示词能够预测该组合。若上限有明显收益、Stage42 路由器没有跟上，差距来自路由预测能力或信息不足；若上限也没有收益，则现有七档候选库的逐题互补性不足。', '',
        '主运行原始推理与逐题结果均已完成。资源入口在最终汇总时因将可见 GPU UUID 转为整数而退出；未重跑 GPU。本报告由独立 CPU 汇总程序从全部 27 份原始 trial 复核生成。', '',
        f"运行目录：`runs/{out.name}`；GPU 程序：`tools/measure_route5_oracle_ceiling_stage43_v1.py`；汇总程序：`tools/{Path(__file__).name}`。未读取历史留出集。"]
    with report_path.open('x') as stream:
        stream.write('\n'.join(report) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('Report:', report_path)
    print('Receipt:', out / 'postprocess_receipt.json')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('usage: summarize_route5_oracle_ceiling_stage43_v1.py RUN_DIR')
    main(sys.argv[1])
