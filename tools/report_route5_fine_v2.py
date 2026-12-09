"""Verified, aggregate-only Stage41 development report. Additive output."""
import argparse
from pathlib import Path
from full_context_experiment_v1 import write
from route5_accuracy_labels_v2 import load, require
from stage1_benchmark_v2 import sha256

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('bank-run','labels-run','training-run','timing-run','out'):
        ap.add_argument('--'+name,required=True,type=Path)
    a=ap.parse_args()
    bank=load(a.bank_run/'bank.json'); labels=load(a.labels_run/'summary.json')
    result=load(a.training_run/'summary.json'); head=load(a.training_run/'headroom.json')
    for directory in (a.labels_run,a.training_run): require(load(directory/'verification.json')['passed'],'Unverified result')
    require(load(a.bank_run/'gpu_work_complete.json')['passed'] and bank['usable_for_main'],'Unverified bank')
    lines=['# Stage41：四档扩展到七档的 Route5 实验','',
        '新增 K14、K18、K22，形成 K12/14/16/18/20/22/24。原四个层组合保持不变。',
        '新组合仅使用原 C4 TRAIN800 文本，通过已有全局贪心路径起点比较及两轮完整单交换搜索选择；目标为联合 KL，保护原始层0、1，不声称全局最优。',
        '', '## 评估范围','',
        '任务数据是原训练来源的6144题训练与1536题开发校准，校准集已用于此前研究。没有读取或评分保留集，不能作为新的独立测试结果。',
        '全部七档在同一轮、同一批题上随机交错测量三次。旧四档得分和正确性必须与历史结果一致。训练成本代理包含输入传输及缓存式多选题评分，不含路由器。',
        f'旧四档最大得分误差：{labels["old_four_max_score_error"]:.8g}。','',
        '## 静态档位','',
        '| K | C4 TRAIN KL | 训练准确率 | 校准准确率 | 校准评分代理 ms/题 |',
        '|---:|---:|---:|---:|---:|']
    for route,t,c in zip(bank['routes'],head['train']['static'],head['calibration']['static']):
        lines.append(f'| {route["k"]} | {route["train_kl"]:.4f} | {100*t["accuracy"]:.2f}% | {100*c["accuracy"]:.2f}% | {1000*c["cost_proxy_seconds"]/c["records"]:.2f} |')
    lines+=['','## 理想选择的收益空间','','以下 oracle 知道每题所有答案正确性，是不可部署的精确成本下界；所有档位均保留，平均值被支配的档位也可能在个别题上有用。',
        '', '| 划分 | 动作数 | 允许下降 pp | 准确率 | 代理时间下降 | 平均 K |',
        '|---|---:|---:|---:|---:|---:|']
    for split in ('train','calibration'):
        for name,rows in head[split]['oracles'].items():
            for r in rows:
                lines.append(f'| {split} | {name} | {100*r["tolerance"]:.0f} | {100*r["accuracy"]:.2f}% | {100*r["proxy_saving_fraction"]:.2f}% | {r["mean_k"]:.2f} |')
    lines+=['','## 提示词路由：相同训练方法比较四档与七档','',
        '使用经核验的完整提示词 embedding 池化；每折只用训练部分拟合 PCA32。六个三分类头预测各档相对K12的 loss/tie/gain，全部平局样本参与。',
        '每头正则强度用三折 OOF 差值 MSE 选择。四档和七档共用相同模型头，只限制可选动作；每组成本权重只用 OOF 选择一次，要求准确率损失≤1pp、计入假定0.9ms路由开销后代理时间减少≥1%。无合格点即回退静态K12。校准仅复核锁定策略，不重新调阈值。',
        '', '| 动作 | 划分 | 策略 | 准确率 | 相对K12 pp | 代理时间下降 | 平均K |',
        '|---|---|---|---:|---:|---:|---:|']
    for name,r in result['arms'].items():
        for split in ('oof','calibration'):
            m=r[split]
            lines.append(f'| {name} | {split} | {r["policy"]["kind"]} | {100*m["accuracy"]:.2f}% | {m["delta_pp"]:+.2f} | {100*m["proxy_saving_fraction"]:.2f}% | {m["mean_k"]:.2f} |')
    lines+=['','### 不看提示词的混合对照','',
        '仅用训练集拟合固定随机混合比例；下表是锁定比例在校准集的数学期望，并非实测随机运行。动态必须与此对照区分。','',
        '| 动作 | 期望准确率 | 相对K12 pp | 期望代理时间下降 |','|---|---:|---:|---:|']
    for name,r in result['constant_mixtures'].items():
        m=r['calibration']; lines.append(f'| {name} | {100*m["expected_accuracy"]:.2f}% | {m["expected_delta_pp"]:+.2f} | {100*m["expected_proxy_saving_fraction"]:.2f}% |')
    lines+=['','## 置信度回退辅助诊断','',
        '这是另一种执行方案：先运行较深剪枝模型，根据无标签 top1−top2 评分差决定是否完整重跑K12。计入被丢弃的首轮计算，不复用跨路由KV。它不是仅凭提示词选择一次的路由器，也不是自由生成任务的完整验证。阈值只用训练集选择，校准仅复核。','',
        '| 首轮K | 训练是否通过门槛 | 校准准确率 | 校准变化pp | 校准代理时间下降 | 校准回退率 |',
        '|---:|---|---:|---:|---:|---:|']
    for r in result['confidence_cascades']:
        m=r['calibration']
        if m is None: lines.append(f'| {r["first_k"]} | 否 | — | — | — | — |')
        else: lines.append(f'| {r["first_k"]} | 是 | {100*m["accuracy"]:.2f}% | {m["delta_pp"]:+.2f} | {100*m["proxy_saving_fraction"]:.2f}% | {100*m["fallback_fraction"]:.2f}% |')
    lines+=['','## 实际运行时间','']
    if (a.timing_run/'verification.json').exists():
        require(load(a.timing_run/'verification.json')['passed'],'Timing verification failed')
        timed=load(a.timing_run/'summary.json')
        lines+=['同一校准集四等分到四张卡，所有策略在各分片上重复三次。时间是四分片用时之和的中位数，可比较串行等效成本，不是并发服务吞吐量。动态时间包括路由和回退；静态模型实际移除未用层，动态权重常驻。输入已分词，模型/布局装载时间另记。',
            '', '| 策略 | 准确率 | 对K12 pp | 1536题串行等效秒 | 时间下降 | 峰值已分配GiB |',
            '|---|---:|---:|---:|---:|---:|']
        for r in timed['policies']:
            lines.append(f'| {r["name"]} | {100*r["accuracy"]:.2f}% | {r["delta_pp_vs_k12"]:+.2f} | {r["serial_equivalent_seconds_median"]:.3f} | {100*r["time_saving_vs_physical_k12"]:.2f}% | {r["peak_allocated_bytes_max"]/2**30:.2f} |')
        winners=[r['name'] for r in timed['policies'] if r['kind']!='static' and r['delta_pp_vs_k12']>=-1 and r['time_saving_vs_physical_k12']>=.01]
        lines+=['', '达到本轮开发门槛的动态方案：'+('、'.join(winners) if winners else '无')+'。若有通过点，仍需新的独立评估及非路由混合对照实测。']
    else:
        skip=a.timing_run.parent/(a.timing_run.name+'_skipped.json')
        require(skip.exists() and load(skip)['passed'],'Missing timing or explicit skip receipt')
        lines+=['无方案通过预定的训练选择和校准复核门槛，因此未启动新的GPU实际测速。不将代理时间或oracle结果表述为实际加速。']
    lines+=['','## 产物','',f'- 搜索：`{a.bank_run.name}`',f'- 标签：`{a.labels_run.name}`',
        f'- 训练诊断：`{a.training_run.name}`',f'- 测速：`{a.timing_run.name}`',
        '- 原始程序、模型、数据与历史结果保留；仅新增程序及产物。','']
    with a.out.open('x') as f: f.write('\n'.join(lines))
    print(a.out)

if __name__=='__main__': main()
