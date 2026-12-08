"""Stage40 report with corrected matched-count labels and exclusive output writes."""
import argparse
import hashlib
import json
from pathlib import Path


def load(path): return json.loads(Path(path).read_text())


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''): h.update(block)
    return h.hexdigest()


def fmt(value):
    return f'{value:+.4f}' if isinstance(value, (int, float)) else str(value)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--receipt', type=Path, required=True)
    a = p.parse_args(); assert not a.output.exists() and not a.receipt.exists()
    run = a.run.resolve(); summary, protocol = load(run/'summary.json'), load(run/'protocol.json')
    verification = load(run/'verification.json'); assert summary['passed'] and verification['passed']
    assert summary['holdout_parsed_or_scored'] is False and summary['actual_speedup_measured'] is False
    assert len(summary['arms']) == 9
    for path, digest in {**protocol['source_sha256'], **protocol['input_sha256']}.items():
        assert sha256(path) == digest, 'Changed provenance: ' + path
    grouped = {}
    for row in summary['arms']: grouped.setdefault(row['arm'], []).append(row)
    assert set(grouped) == {'embedding', 'constant', 'length'}
    emb = grouped['embedding']; eligible = [r for r in emb if r['passes']]
    lines = ['# Stage40：受约束成本门控 CPU 诊断结果', '',
        '本轮是 Stage39 失败后预先限定的最后一轮同候选库诊断。它直接优化 K12/K16 的成本代理和硬准确率约束，使用全文 embedding、长度控制和无输入常数控制；每种方案保留三个初始化种子。没有读取留出集，也没有测量 GPU 端到端速度。', '',
        '结论：全文门控三个种子均未同时通过 OOF 与校准门槛，不能进入真实计时。它们在开发校准上少答对 16～19 题（1.04～1.24pp），虽然成本代理下降约 4.5%；OOF 少答对 136～148 题（2.21～2.41pp）。这说明固定损失约束在训练折内选点仍无法稳定泛化到校准集。', '',
        '| 方案 | 种子 | 训练选点 | OOF 准确率差 /pp | OOF 代理节省 % | 校准准确率差 /pp | 校准代理节省 % | 通过 |',
        '|---|---:|---:|---:|---:|---:|---:|---|']
    for row in summary['arms']:
        lines.append(f"| {row['arm']} | {row['seed']} | {'回退K12' if row['fallback'] else row['selected_step']} | {row['oof']['delta_pp']:+.4f} | {row['oof']['estimated_saving_percent']:+.4f} | {row['calibration']['delta_pp']:+.4f} | {row['calibration']['estimated_saving_percent']:+.4f} | {'是' if row['passes'] else '否'} |")
    lines += ['', '主门槛固定为：多组合、准确率损失不超过 1pp、成本代理节省至少 1%、并在 OOF 和校准中同时超过任务内等比例随机及同切换数量的旧 embedding_hard 排序。固定门控成本为 0.9ms/题，来自协议中的开发假设，不是本轮实测。常数门控按固定 >0.5 硬阈值无法混合两路，按预注册规则静态回退；这不等于证明常数随机混合无效。', '',
        '| 方案 | OOF 切换数 | OOF 比任务随机多答对 | OOF 比旧排序多答对 | 校准比任务随机多答对 | 校准比旧排序多答对 |',
        '|---|---:|---:|---:|---:|---:|']
    for row in summary['arms']:
        o, c = row['oof'], row['calibration']
        lines.append(f"| {row['arm']}-{row['seed']} | {o['switched']} | {fmt(o['net_correct_change']-o['task_matched_random_expected_change'])} | {fmt(o['net_correct_change']-o['old_score_same_count_net_change'])} | {fmt(c['net_correct_change']-c['task_matched_random_expected_change'])} | {fmt(c['net_correct_change']-c['old_score_same_count_net_change'])} |")
    lines += ['', '训练只在每个折的拟合部分估计 PCA、成本归一化和门控；硬动作只检查步骤 0/100/…/600，未用 OOF 或校准选步骤、阈值、正则或种子。完整训练集按相同规则冻结一次，再评估校准集。常数、长度和全部种子均保留。', '', '这轮失败只约束当前全文池化、K12/K16 候选、数据和训练预算。结合 Stage38 直接损益预测及 Stage39 上下文/平滑标签均未达到门槛，继续在同一校准集上调线性目标、标签或阈值的收益证据不足。若继续路线5，需要改变可用信息或系统结构：例如加入独立且足够便宜的语义编码器，或改为先做便宜推理再按输出置信度后验回退；后者不再是当前的纯提示词先验路由，且须重新核算二次推理成本。联合 LoRA/恢复训练同样是新的质量恢复路线。', '', '来源与核验：']
    evidence = {str(run/'summary.json'): sha256(run/'summary.json'), str(run/'protocol.json'): sha256(run/'protocol.json'), str(run/'verification.json'): sha256(run/'verification.json'), str(Path(__file__).resolve()): sha256(Path(__file__))}
    for path, digest in evidence.items(): lines.append(f'- `{Path(path).name}` SHA256：`{digest}`。')
    lines.append('- 仅写聚合报告和回执；不含题目、逐题预测、标识或权重。此 v2 更正未发布 v1 中匹配数量比较表的标题，数值不变；旧文件保留。Stage39 提取及哈希核验已全部完成，报告中收尾等待仅描述执行过程。')
    receipt = {'passed': True, 'embedding_all_three_seeds_gate': summary['embedding_all_three_seeds_gate'],
        'eligible': [r['arm'] + '-' + str(r['seed']) for r in eligible], 'holdout_parsed_or_scored': False,
        'actual_speedup_measured': False, 'evidence_sha256': evidence}
    with a.output.open('x') as stream: stream.write('\n'.join(lines) + '\n')
    with a.receipt.open('x') as stream: stream.write(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'passed': True, 'eligible': receipt['eligible'], 'output': str(a.output)}))


if __name__ == '__main__': main()
