"""Report all Stage39 arms and apply the preregistered fixed-coverage gate.

Reads verified train/cal aggregate artifacts only. Writes new public files;
never publishes prompts, identifiers, predictions or model parameters.
"""
import argparse
import hashlib
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_text())


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def coverage(arm, split, fraction=.3):
    row, = [x for x in arm[split]['top_delta_coverage'] if x['target_fraction'] == fraction]
    counts = row['selected_change_counts']
    change = counts['gain'] - counts['loss']
    assert row['correct_count'] == arm[split]['baseline_correct_count'] + change
    assert abs(row['delta_pp'] - 100 * change / arm[split]['records']) < 1e-10
    return row, change


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-run', type=Path, required=True)
    parser.add_argument('--context-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists() and not args.receipt.exists()
    training, context = args.training_run.resolve(), args.context_run.resolve()
    summary, extraction = load(training / 'summary.json'), load(context / 'summary.json')
    for run in (training, context):
        assert load(run / 'verification.json')['passed']
    assert summary['passed'] and extraction['passed'] and not extraction['probe']
    assert summary['records'] == {'train': 6144, 'calibration': 1536}
    assert extraction['records'] == 7680 and load(context / 'status.json')['exit_code'] == 0
    assert not summary['holdout_parsed_or_scored'] and not extraction['holdout_parsed_or_scored']
    protocol = load(training / 'protocol.json')
    hashes = {**protocol['source_sha256'], **protocol['inputs_sha256']}
    for path, digest in hashes.items():
        assert sha256(path) == digest, 'Historical source or input changed: ' + path
    assert sha256(context / 'private_context_all.npz') == extraction['pooled_sha256']
    arms = {r['arm']: r for r in summary['arms']}
    assert list(arms) == ['embedding_hard', 'embedding_soft', 'hidden2_hard', 'hidden2_soft']
    control = arms['embedding_hard']
    assert control['historical_replay']['passed']
    gates = []
    for name, arm in arms.items():
        cal, cal_change = coverage(arm, 'calibration')
        oof, oof_change = coverage(arm, 'oof')
        checks = {
            'calibration_loss_at_most_15': cal_change >= -15,
            'calibration_improves_old_control': cal_change > coverage(control, 'calibration')[1],
            'calibration_improves_task_matched_random': cal['excess_delta_pp_over_within_task_random'] > 0,
            'oof_improves_old_control': oof_change > coverage(control, 'oof')[1],
            'oof_improves_task_matched_random': oof['excess_delta_pp_over_within_task_random'] > 0,
        }
        gates.append({'arm': name, 'is_control': name == 'embedding_hard',
            'primary_coverage': .3, 'calibration_net_change': cal_change,
            'oof_net_change': oof_change, 'checks': checks,
            'proceed_to_engineering': name != 'embedding_hard' and all(checks.values())})
    eligible = [r['arm'] for r in gates if r['proceed_to_engineering']]
    lines = ['# Stage39：全文上下文与平滑监督四组对照结果', '',
        ('通过预先固定的开发门槛：' + '、'.join(eligible) + '。仍需冻结在线策略并实测总用时。') if eligible else
        '三个新方案均未通过预先固定的开发门槛，本轮没有得到值得进入端到端计时的新路由方案。', '',
        '本轮只使用 6,144 道训练题和 1,536 道既有校准题；校准集是开发数据。三折 OOF 同时用于选正则，因此也不是无偏最终测试。未读取 Stage37 留出分区，未改变覆盖门槛，未启动本轮端到端加速评测。', '',
        '四组共用全文 mean/std/half-difference/log-length 池化、PCA32、三折种子 579 和原六对硬正确性差值 MSE 选参。soft 是按训练任务 margin 尺度构造的平滑监督权重，不是真实联合正确性概率；任务名称不输入推理路由器。H2 为冻结 OPT 第 0、1 层之后的全文表示，不应用末端 LayerNorm。Stage26 曾在不同候选库和 KL 目标上尝试前两层表示，本轮不宣称首次尝试。', '',
        '| 模型 | 正则强度 | OOF 收益/损失 AUC | 校准 收益/损失 AUC | 校准 Δ MSE |',
        '|---|---:|---:|---:|---:|']
    for name, arm in arms.items():
        lines.append(f"| {name} | {arm['strength']} | {arm['oof']['gain_vs_loss_auc']:.6f} | {arm['calibration']['gain_vs_loss_auc']:.6f} | {arm['calibration']['expected_delta_mse']:.6f} |")
    lines += ['', '固定覆盖均按预测 K12→K16 正确性差值降序，切换 floor(N×比例) 道题；同分按输入顺序。这是整批排序诊断，不是已经可在线部署的阈值策略。平均剪层数在相同覆盖下相同；准确率变化相对同分区 K12 静态。', '',
        '| 模型 | 分区 | 覆盖 | 切换数 | 准确率 % | 相对 K12 /pp | 收益/损失 | 超过任务内匹配随机 /pp |',
        '|---|---|---:|---:|---:|---:|---|---:|']
    for name, arm in arms.items():
        for split in ('oof', 'calibration'):
            for fraction in (.1, .2, .3):
                row, _ = coverage(arm, split, fraction)
                c = row['selected_change_counts']
                lines.append(f"| {name} | {split} | {fraction:.0%} | {row['switched']} | {row['accuracy_percent']:.4f} | {row['delta_pp']:+.4f} | {c['gain']}/{c['loss']} | {row['excess_delta_pp_over_within_task_random']:+.4f} |")
    lines += ['', '30% 为主要门槛，20% 为敏感性诊断，10% 完整报告。新方案须：校准净损失不超过 15 题，校准和 OOF 在同一 30% 覆盖下均严格优于原 embedding_hard 对照及自身任务内匹配随机期望。以下逐项保留，其他 AUC/MSE 的改善不替代门槛。', '',
        '| 模型 | 校准损失≤15题 | 校准优于旧对照 | 校准优于任务随机 | OOF优于旧对照 | OOF优于任务随机 | 进入工程评测 |',
        '|---|---|---|---|---|---|---|']
    for row in gates:
        flags = ['是' if value else '否' for value in row['checks'].values()]
        lines.append('| ' + ' | '.join([row['arm']] + flags + [('对照' if row['is_control'] else '是' if row['proceed_to_engineering'] else '否')]) + ' |')
    latency = {}
    lines += ['', 'H2 提取计时使用固定 48 道训练提示词，每张卡重复 3 次；包含输入张量/传输、两层推理、全文池化和特征回传，排除加载、预热、分类头与任务评分。路由提示词含全部选项，与逐选项评分输入不同，不假设前缀或 KV 能免费复用。这些时间不是端到端加速结果。', '',
        '| GPU rank | 平均 ms/题 | 中位数 ms/题 | P95 ms/题 |', '|---|---:|---:|---:|']
    for rank, row in extraction['training_latency_by_rank'].items():
        latency[rank] = {k: row[k] for k in ('training_records', 'repeats', 'mean_seconds', 'median_seconds', 'p95_seconds')}
        lines.append(f"| {rank} | {1000*row['mean_seconds']:.4f} | {1000*row['median_seconds']:.4f} | {1000*row['p95_seconds']:.4f} |")
    lines += ['', f"原控制历史预测复现最大误差为 {control['historical_replay']['maximum_error']:.3g}；全部模型 float32 折叠误差通过检查。工程探针核对 H2 与完整 OPT hidden_states[2]，主提取核对所有全文 embedding 池化，最大误差 {extraction['embedding_reference_max_error']:.3g}。特征提取为四 GPU/42 CPU，训练为两 CPU。", '',
        '提取控制器在汇总阶段重复读取 NPZ 内的完整数组，造成不必要的收尾等待。保留已冻结 v1 源码及原输出，等待完整核验；该离线汇总问题不改变特征值，也不在上述 H2 请求计时区间内。后续若复用提取程序，应新增版本一次加载各数组。', '',
        '本轮结果只约束当前数据、表示和目标；不证明提示词动态剪枝不可行。任何下一步仍须保留真实路由成本、冻结策略及新的独立评测。', '',
        '来源与核验：', '']
    evidence = {str(path): sha256(path) for path in (training / 'summary.json', training / 'protocol.json',
        training / 'verification.json', context / 'summary.json', context / 'verification.json', Path(__file__))}
    for path, digest in evidence.items():
        lines.append(f'- `{Path(path).parent.name}/{Path(path).name}` SHA256：`{digest}`。')
    lines.append(f'- 报告重新核对 {len(hashes)} 个历史源码与输入哈希；仅写新报告和汇总，不包含题目、逐题预测、标识或权重。')
    receipt = {'passed': True, 'gates': gates, 'eligible_arms': eligible, 'latency': latency,
        'evidence_sha256': evidence, 'verified_source_input_files': len(hashes),
        'holdout_parsed_or_scored': False, 'end_to_end_speedup_measured': False}
    with args.output.open('x') as stream:
        stream.write('\n'.join(lines) + '\n')
    with args.receipt.open('x') as stream:
        json.dump(receipt, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'passed': True, 'eligible_arms': eligible, 'report': str(args.output)}))


if __name__ == '__main__':
    main()
