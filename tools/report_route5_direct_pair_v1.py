"""Create an exclusive Chinese report from a completed Stage38 CPU pilot.

Reads only completed summary/protocol/verification JSON and hashes the existing
source/input files declared by that protocol. It does not parse prompts, labels,
prediction arrays, or checkpoint contents, and never selects a model or policy.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path


ARMS = ('six_pair_pca32', 'direct_pair_pca32', 'direct_pair_pca128')
BASELINES = ('global_prior', 'task_prior_diagnostic', 'length_prior')
LABELS = {'six_pair_pca32': '原六对预测 / PCA32',
          'direct_pair_pca32': '直接 K12→K16 / PCA32',
          'direct_pair_pca128': '直接 K12→K16 / PCA128',
          'global_prior': '训练总体先验',
          'task_prior_diagnostic': '训练任务先验（诊断）',
          'length_prior': '训练长度分组先验'}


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


def number(value, digits=4, signed=False):
    if value is None:
        return '—'
    require(math.isfinite(float(value)), 'Nonfinite report metric')
    return format(float(value), ('+' if signed else '') + '.' + str(digits) + 'f')


def verify_metrics(metrics, records, partition):
    require(metrics['records'] == records and metrics['partitions'] == [partition],
            'Unexpected metric partition or count')
    require(metrics['baseline_index'] == 0 and metrics['alternative_index'] == 1
            and metrics['baseline_k'] == 12 and metrics['alternative_k'] == 16,
            'Unexpected route pair')
    require(metrics['diagnostic_only'] is True, 'Expected diagnostic metrics')
    require(sum(metrics['change_counts'].values()) == records, 'Change count mismatch')
    coverages = metrics['top_delta_coverage']
    require(len(coverages) == 3, 'Missing fixed coverage')
    for numerator, row in zip((1, 2, 3), coverages):
        require(row['target_fraction'] == numerator / 10
                and row['switched'] == records * numerator // 10,
                'Fixed coverage changed')
        count = row['selected_change_counts']
        require(sum(count.values()) == row['switched'], 'Selected change count mismatch')
        difference = count['gain'] - count['loss']
        require(row['correct_count'] == metrics['baseline_correct_count'] + difference,
                'Selected correctness mismatch')
        require(abs(row['delta_pp'] - 100 * difference / records) < 1e-10,
                'Selected accuracy delta mismatch')
        require(abs(row['mean_k'] - (12 + 4 * row['switched'] / records)) < 1e-10,
                'Selected mean K mismatch')
        global_expected = 100 * row['switched'] / records * metrics['mean_observed_delta']
        require(abs(row['global_matched_rate_random']['expected_delta_pp'] - global_expected) < 1e-10,
                'Global random expectation mismatch')
        within_expected = 0.0
        for task, task_row in row['per_task'].items():
            within_expected += task_row['switched'] * metrics['per_task'][task]['mean_observed_delta']
        require(abs(row['within_task_matched_rate_random']['expected_delta_pp']
                    - 100 * within_expected / records) < 1e-10,
                'Within-task random expectation mismatch')


def make_report(run, report):
    run, report = Path(run).resolve(), Path(report).resolve()
    require(run.is_dir(), 'Run directory missing')
    require(not report.exists(), 'Report already exists')
    require(not (run / 'failure.json').exists(), 'Run has a failure receipt')
    paths = {name: run / f'{name}.json' for name in ('summary', 'protocol', 'verification')}
    require(all(path.is_file() for path in paths.values()), 'Training has not completed')
    hashes = {name: sha256(path) for name, path in paths.items()}
    summary, protocol, verification = (load(paths[name]) for name in ('summary', 'protocol', 'verification'))
    require(summary['passed'] is True and verification['passed'] is True, 'Training verification failed')
    require(protocol['stage'] == 38 and protocol['gpu_used'] is False and verification['cpu_only'] is True,
            'Unexpected experiment or execution mode')
    require(all(source['holdout_parsed_or_scored'] is False for source in (summary, protocol, verification)),
            'Pilot accessed holdout')
    require(summary['deployment_policy_selected'] is False and protocol['deployment_policy_selected'] is False,
            'Deployment policy was selected')
    require(summary['all_arms_retained'] is True and verification['all_arms_retained'] is True,
            'Not all prespecified arms retained')
    require(verification['source_input_feature_hashes_preserved'] is True
            and verification['all_tokens_used'] is True
            and verification['fold_local_representation'] is True
            and verification['folded_predictions_verified'] is True, 'Incomplete training checks')
    require(protocol['arms'] == list(ARMS) and protocol['coverage_fractions'] == [.1, .2, .3]
            and protocol['cv_folds'] == 3, 'Prespecified arm/coverage/fold design changed')
    sources, inputs = protocol['source_sha256'], protocol['inputs_sha256']
    require(sources and inputs, 'Missing source/input hash inventory')
    for raw_path, digest in {**sources, **inputs}.items():
        path = Path(raw_path)
        require(path.is_file() and sha256(path) == digest, f'Existing source/input hash changed: {path}')
    records = summary['records']
    require(records == {'train': 6144, 'calibration': 1536}
            and protocol['training_records'] == records['train']
            and protocol['calibration_records'] == records['calibration'], 'Training/calibration count changed')
    arms = {row['arm']: row for row in summary['arms']}
    require(len(summary['arms']) == len(arms) == 3 and set(arms) == set(ARMS), 'Missing or duplicate model arm')
    require(set(summary['baselines']) == set(BASELINES), 'Missing reference baseline')
    all_results = [(name, arms[name]) for name in ARMS]
    all_results += [(name, summary['baselines'][name]) for name in BASELINES]
    for name, entry in all_results:
        for group, partition in (('oof', 'train'), ('calibration', 'calibration')):
            metrics = entry[group]
            verify_metrics(metrics, records[partition], partition)
            canonical = arms[ARMS[0]][group]
            require(all(metrics[key] == canonical[key] for key in
                        ('change_counts', 'baseline_correct_count', 'alternative_correct_count')),
                    f'Paired target labels differ: {name}/{group}')
    historical = arms['six_pair_pca32']['historical_control_replay']
    require(historical['passed'] is True and historical['selected_strength_identical'] is True
            and historical['max_prediction_error'] <= 1e-6, 'Historical control replay failed')
    require(all(arms[name]['historical_control_replay'] is None for name in ARMS[1:]),
            'Unexpected historical replay attribution')
    require(all(arms[name]['folded_float32_max_error'] <= 5e-4 for name in ARMS),
            'Folded prediction verification failed')

    old_cal = arms['six_pair_pca32']['calibration']
    direct_cal = [arms[name]['calibration'] for name in ARMS[1:]]
    no_improvement = all(metric['gain_vs_loss_auc'] is not None
                         and old_cal['gain_vs_loss_auc'] is not None
                         and metric['gain_vs_loss_auc'] <= old_cal['gain_vs_loss_auc']
                         and metric['expected_delta_mse'] > metric['constant_reference_mse']
                         for metric in direct_cal)
    below_task_random = all(row['excess_delta_pp_over_within_task_random'] < 0
                            for metric in direct_cal for row in metric['top_delta_coverage'][1:])
    finding = ('本轮未看到直接预测带来明确改善：两个直接模型的校准收益/损失 AUC 均低于原对照，'
               'Δ MSE 均高于训练总体常数先验的误差。' if no_improvement else
               '下列结果完整保留三种模型，不依据单个开发指标选择胜出方案。')
    if below_task_random:
        finding += ' 两个直接模型在 20% 和 30% 覆盖下的准确率变化均低于保持任务切换比例的随机期望。'
    if no_improvement:
        finding += ' 这些结果不提供启动端到端加速实验的正面依据。'
    finding += ' 本轮没有实测推理速度。'

    lines = ['# Stage38：直接预测 K12→K16 损益的训练与校准诊断', '',
             finding, '',
             '本轮保留原六对预测 PCA32、直接预测 PCA32、直接预测 PCA128 三个方案，比较其识别“改用 K16 后答对/答错变化”的能力。所有结果来自既有训练与校准分区；未读取或评分留出分区，未选择部署策略。', '',
             f'训练 {records["train"]:,} 题，校准 {records["calibration"]:,} 题。全文 embedding 的汇聚方式保持不变；标准化/PCA 在交叉验证各折内只用拟合部分建立。三折 OOF 用于正则强度选择，因此选中强度的 OOF 是开发证据，不是嵌套交叉验证的无偏性能估计。校准集也是此前已使用的开发集，不能当作新的最终测试。', '',
             '标签 Δ = correct(K16) − correct(K12)：+1 为收益，−1 为损失，0 为结果相同。MSE 越低越好；收益/损失 AUC 只比较非零标签，损失/其他 AUC 使用负预测 Δ 并保留标签为零的样本。同分按半分计算；仅有一类时 AUC 显示“—”。', '',
             '| 分区 | K12 正确数 / 准确率 % | K16 正确数 / 准确率 % | 收益 / 损失 / 不变 | 全切换准确率差 /pp |',
             '|---|---:|---:|---|---:|']
    for group, label in (('oof', '训练'), ('calibration', '校准')):
        metric = arms[ARMS[0]][group]
        counts = metric['change_counts']
        lines.append(f'| {label} | {metric["baseline_correct_count"]} / {number(metric["baseline_accuracy_percent"])} | '
                     f'{metric["alternative_correct_count"]} / {number(metric["alternative_accuracy_percent"])} | '
                     f'{counts["gain"]} / {counts["loss"]} / {counts["tie"]} | {number(metric["all_switch_delta_pp"], signed=True)} |')
    lines += ['', '| 模型 | 正则强度 | PCA 维数 | OOF Δ MSE | OOF 收益/损失 AUC | OOF 损失/其他 AUC | 校准 Δ MSE | 校准 收益/损失 AUC | 校准 损失/其他 AUC |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name in ARMS:
        entry = arms[name]
        oof, cal = entry['oof'], entry['calibration']
        values = [number(metric[key], 6) for metric in (oof, cal)
                  for key in ('expected_delta_mse', 'gain_vs_loss_auc', 'harm_vs_rest_auc')]
        lines.append(f'| {LABELS[name]} | {entry["strength"]} | {entry["components"]} | ' + ' | '.join(values) + ' |')
    reference_mse = arms[ARMS[0]]['calibration']['constant_reference_mse']
    prior = arms[ARMS[0]]['calibration']['reference_delta']
    lines += ['', f'由全部训练题给出的总体常数 Δ 先验为 {number(prior, 6, signed=True)}，在校准集上的 MSE 为 {number(reference_mse, 6)}。原六对模型按训练 OOF 的六对相对 MSE 选择正则强度；直接预测模型按 K12→K16 的 Δ MSE 选择，因此两者的选参目标不同，表中报告的都是同一 K12→K16 Δ 指标。', '',
              '| 基线 | OOF Δ MSE | OOF 收益/损失 AUC | OOF 损失/其他 AUC | 校准 Δ MSE | 校准 收益/损失 AUC | 校准 损失/其他 AUC |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for name in BASELINES:
        entry = summary['baselines'][name]
        values = [number(metric[key], 6) for metric in (entry['oof'], entry['calibration'])
                  for key in ('expected_delta_mse', 'gain_vs_loss_auc', 'harm_vs_rest_auc')]
        lines.append(f'| {LABELS[name]} | ' + ' | '.join(values) + ' |')
    lines += ['', '基线均只从对应训练数据估计：总体先验、按任务均值、按提示词长度四分位分组均值。OOF 每折用该折拟合部分，校准预测用完整训练集。任务先验需要任务标识，仅用于诊断，不表示可用于未知任务的部署路由。', '',
              '下表按预测 Δ 从高到低切换固定比例的校准题，数量严格为 floor(N×比例)，同分沿用输入顺序。所有比例均预先固定并完整报告；这需要对整批题排序，仅用于诊断，不是在线逐题阈值策略。', '',
              '| 模型或基线 | 覆盖目标 | 切换题数 | 准确率 % | 相对 K12 /pp | 选中收益 / 损失 / 不变 | 平均 K | 全局随机期望差 /pp | 任务内随机期望差 /pp | 超过任务内随机 /pp |',
              '|---|---:|---:|---:|---:|---|---:|---:|---:|---:|']
    for name, entry in all_results:
        for row in entry['calibration']['top_delta_coverage']:
            counts = row['selected_change_counts']
            lines.append(f'| {LABELS[name]} | {round(100 * row["target_fraction"])}% | {row["switched"]} | '
                         f'{number(row["accuracy_percent"])} | {number(row["delta_pp"], signed=True)} | '
                         f'{counts["gain"]} / {counts["loss"]} / {counts["tie"]} | {number(row["mean_k"])} | '
                         f'{number(row["global_matched_rate_random"]["expected_delta_pp"], signed=True)} | '
                         f'{number(row["within_task_matched_rate_random"]["expected_delta_pp"], signed=True)} | '
                         f'{number(row["excess_delta_pp_over_within_task_random"], signed=True)} |')
    lines += ['', '全局随机期望保持总切换数不变；任务内随机期望还保持路由器实际分配给各任务的切换数不变，用于区分任务配比与任务内排序的贡献。期望由真实配对标签计算，是事后诊断量，不是部署时可获得的正确性或用时预测。总体常数基线的同分顺序也不等于随机抽样，表中单列其实际排序结果与解析随机期望。', '',
              '| 模型或基线 | 校准任务 | 题数 | 收益 / 损失 / 不变 | Δ MSE | 收益/损失 AUC | 损失/其他 AUC |',
              '|---|---|---:|---|---:|---:|---:|']
    for name, entry in all_results:
        for task, metric in sorted(entry['calibration']['per_task'].items()):
            counts = metric['change_counts']
            lines.append(f'| {LABELS[name]} | {task} | {metric["records"]} | '
                         f'{counts["gain"]} / {counts["loss"]} / {counts["tie"]} | '
                         f'{number(metric["expected_delta_mse"], 6)} | {number(metric["gain_vs_loss_auc"], 6)} | '
                         f'{number(metric["harm_vs_rest_auc"], 6)} |')
    lines += ['', f'原六对 PCA32 对照已复现 Stage36 历史预测：正则强度一致，最大预测绝对误差为 {historical["max_prediction_error"]:.3g}，通过 ≤1e−6 检查。三个模型折叠为 float32 后与训练预测的误差均通过 ≤5e−4 检查。训练过程核验记录全文 token 使用、折内表示拟合、CPU 执行及原始源码/输入/特征文件保持不变。', '',
              '本报告没有挑选胜出方案、调整覆盖比例、计算 p 值或宣称可部署加速。平均 K 只是计算量代理；本轮没有实测端到端时间、自由生成吞吐或显存收益。后续是否推进到路由策略校准与实际计时，需要结合这些开发诊断另行决定。', '',
              '来源与核验：', '',
              f'- 运行目录：`{run.name}`。',
              f'- `summary.json` SHA256：`{hashes["summary"]}`。',
              f'- `protocol.json` SHA256：`{hashes["protocol"]}`。',
              f'- `verification.json` SHA256：`{hashes["verification"]}`。',
              f'- 本次报告生成重新核对协议列出的 {len(sources)} 个源码和 {len(inputs)} 个输入文件哈希，仅读取文件字节做校验，不在报告中复制样本、预测数组或权重内容。',
              f'- 报告程序：`tools/{Path(__file__).name}`；SHA256：`{sha256(Path(__file__))}`。',
              '- 三个模型及全部固定覆盖点均保留。报告以新路径独占创建，既有实验文件不作修改。']
    for name, path in paths.items():
        require(sha256(path) == hashes[name], f'Completion evidence changed while reporting: {name}')
    for raw_path, digest in {**sources, **inputs}.items():
        require(sha256(raw_path) == digest, f'Existing evidence changed while reporting: {raw_path}')
    with report.open('x') as stream:
        stream.write('\n'.join(lines) + '\n')
    return {'passed': True, 'report': str(report), 'report_sha256': sha256(report),
            'source_and_input_hashes_verified': True, 'holdout_parsed_or_scored': False,
            'existing_files_modified': False, 'all_arms_reported': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(make_report(args.run, args.report), ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
