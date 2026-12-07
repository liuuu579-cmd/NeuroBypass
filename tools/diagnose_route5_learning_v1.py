"""CPU-only Stage33 train/calibration learning audit; never opens holdout files."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[-4:])
import hashlib
import json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'runs/stage33_route5_accuracy_20261116_03_router_main'
JSON_OUT = ROOT / 'analysis/stage34_learning_diagnosis_20261123.json'
REPORT_OUT = ROOT / 'analysis/STAGE34_LEARNING_DIAGNOSIS_20261123.zh-CN.md'
INPUT_HASHES = {}


def read(path, rows=False):
    assert 'holdout' not in path.name
    payload = path.read_bytes()
    INPUT_HASHES[str(path)] = hashlib.sha256(payload).hexdigest()
    return [json.loads(line) for line in payload.splitlines() if line.strip()] if rows else json.loads(payload)


def targets(rows):
    return np.array([[r['correct'] for r in row['routes']] for row in rows], dtype=float)


def bce(y, p):
    p = np.clip(p, 1e-8, 1 - 1e-8)
    return float(-(y * np.log(p) + (1 - y) * np.log1p(-p)).mean())


def auc(y, score):
    positive = np.asarray(y).astype(bool)
    n = int(positive.sum())
    m = len(y) - n
    if not n or not m:
        return None
    ranks = rankdata(score, method='average')
    return float((ranks[positive].sum() - n * (n + 1) / 2) / (n * m))


def pair_metrics(y, p, a, b):
    delta = y[:, b] - y[:, a]
    pred_delta = p[:, b] - p[:, a]
    discordant = delta != 0
    return {'reference_k': 12 + 4 * a, 'candidate_k': 12 + 4 * b,
        'gain': int((delta > 0).sum()), 'loss': int((delta < 0).sum()),
        'tie': int((delta == 0).sum()), 'discordant_gain_auc': auc(delta[discordant] > 0, pred_delta[discordant]),
        'loss_auc_all_rows': auc(delta < 0, -pred_delta),
        'observed_mean_delta': float(delta.mean()), 'predicted_mean_delta': float(pred_delta.mean()),
        'predicted_delta_std': float(pred_delta.std())}


def prediction_metrics(y, p, task_values):
    centered = p - p.mean(0)
    ss = float(np.square(centered).sum())
    singular = np.linalg.svd(centered, compute_uv=False)
    common = centered.mean(1, keepdims=True)
    between = sum(int((task_values == task).sum()) * np.square(p[task_values == task].mean(0) - p.mean(0)).sum()
        for task in sorted(set(task_values)))
    per_task = {}
    for task in sorted(set(task_values)):
        ix = task_values == task
        per_task[task] = {'records': int(ix.sum()), 'bce': bce(y[ix], p[ix]),
            'accuracy': y[ix].mean(0).tolist(), 'mean_predicted_accuracy': p[ix].mean(0).tolist(),
            'route_auc': [auc(y[ix, j], p[ix, j]) for j in range(4)],
            'pairs': [pair_metrics(y[ix], p[ix], a, b) for a in range(4) for b in range(a + 1, 4)]}
    return {'bce': bce(y, p), 'route_auc': [auc(y[:, j], p[:, j]) for j in range(4)],
        'first_pc_variance_fraction': float(singular[0] ** 2 / ss) if ss > 1e-20 else None,
        'same_shift_variance_fraction': float(4 * np.square(common).sum() / ss) if ss > 1e-20 else None,
        'between_task_variance_fraction': float(between / ss) if ss > 1e-20 else None,
        'common_difficulty_spearman': float(spearmanr(p.mean(1), y.mean(1)).statistic) if ss > 1e-20 else None,
        'pairs': [pair_metrics(y, p, a, b) for a in range(4) for b in range(a + 1, 4)], 'per_task': per_task}


def main():
    assert not JSON_OUT.exists() and not REPORT_OUT.exists()
    rows = {split: read(SOURCE / f'private_{split}_labels.jsonl', rows=True) for split in ('train', 'calibration')}
    assert all(r['split'] == split for split, items in rows.items() for r in items)
    sets = {split: {r['content_sha256'] for r in items} for split, items in rows.items()}
    assert not sets['train'] & sets['calibration']
    ys = {split: targets(items) for split, items in rows.items()}
    tasks = {split: np.array([r['task'] for r in items]) for split, items in rows.items()}
    result = {'scope': 'Existing Stage33 train and calibration only; no holdout read or strategy fitted.',
        'resources': {'cpu_affinity': sorted(os.sched_getaffinity(0)), 'blas_threads': 1, 'gpus': 0},
        'splits': {}, 'predictors': {}, 'histories': {}}
    for split, items in rows.items():
        y = ys[split]
        result['splits'][split] = {'records': len(items), 'route_accuracy': y.mean(0).tolist(),
            'all_correct': int((y.sum(1) == 4).sum()), 'all_wrong': int((y.sum(1) == 0).sum()),
            'mixed_correctness': int(((y.sum(1) > 0) & (y.sum(1) < 4)).sum()),
            'patterns': dict(Counter(''.join(str(int(x)) for x in row) for row in y)),
            'per_task_accuracy': {task: y[tasks[split] == task].mean(0).tolist() for task in sorted(set(tasks[split]))}}
    for seed in (579, 580, 581):
        name = f'prompt_s{seed}'
        selected = read(SOURCE / f'{name}_selected.json')
        history = read(SOURCE / f'{name}_history.json')
        p = np.asarray(selected['calibration_predictions'])
        assert p.shape == ys['calibration'].shape
        result['predictors'][name] = prediction_metrics(ys['calibration'], p, tasks['calibration'])
        result['histories'][name] = {'selected_epoch': selected['selected_epoch'],
            'selected_calibration_bce': selected['calibration_bce'], 'history': history}
    train_prior = ys['train'].mean(0)
    p_constant = np.tile(train_prior, (len(rows['calibration']), 1))
    task_prior = {task: ys['train'][tasks['train'] == task].mean(0) for task in sorted(set(tasks['train']))}
    p_task = np.stack([task_prior[t] for t in tasks['calibration']])
    length = read(SOURCE / 'length_model.json')
    x = (np.log1p([r['prompt_tokens'] for r in rows['calibration']]) - length['center']) / length['scale']
    z = np.stack([np.ones(len(x)), x, x * x], 1) @ np.asarray(length['weights']).T
    p_length = 1 / (1 + np.exp(-z))
    for name, p in [('train_global_prior', p_constant), ('train_task_prior', p_task), ('train_length_model', p_length)]:
        result['predictors'][name] = prediction_metrics(ys['calibration'], p, tasks['calibration'])
    result['input_sha256'] = INPUT_HASHES
    result['program_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for path, expected in INPUT_HASHES.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected
    with JSON_OUT.open('x') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    lines = ['# Stage34：Stage33 学习失败诊断', '',
        '只读取已有训练集 1536 题和校准集 384 题；没有读取留出标签、特征或预测，也没有根据留出结果选新策略。所有原文件只读并做哈希复核。', '',
        '## 训练过拟合', '', '| 种子 | 校准最优轮次 | 最优校准 BCE | 第 24 轮训练 BCE | 第 24 轮校准 BCE |', '|---|---:|---:|---:|---:|']
    for seed in (579, 580, 581):
        h = result['histories'][f'prompt_s{seed}']
        last = h['history'][-1]
        lines.append(f"| {seed} | {h['selected_epoch']} | {h['selected_calibration_bce']:.4f} | {last['train_bce']:.4f} | {last['calibration_bce']:.4f} |")
    lines += ['', '训练 BCE 是当轮 minibatch 优化损失均值，校准 BCE 是该轮结束后 eval 模式；虽然计算时点不同，校准损失随训练大幅升高仍支持严重过拟合。原流程已按最优校准 BCE 回滚，并没有部署最后一轮。', '',
        '## 正确率预测不等于换层收益预测', '',
        'AUC 大于 0.5 表示排序优于随机。右侧 AUC 只看两个组合答案正确性不同的题，以“多剪组合答对、少剪组合答错”为正类，分数为两个预测正确率之差。它直接衡量是否能区分换层收益和损失。', '',
        '| 预测器 | 校准 BCE | K12 正确率 AUC | K16 正确率 AUC | K12→16 收益/损失 AUC | K12→24 收益/损失 AUC |', '|---|---:|---:|---:|---:|---:|']
    for name, m in result['predictors'].items():
        lines.append(f"| {name} | {m['bce']:.4f} | {m['route_auc'][0]:.4f} | {m['route_auc'][1]:.4f} | {m['pairs'][0]['discordant_gain_auc']:.4f} | {m['pairs'][2]['discordant_gain_auc']:.4f} |")
    lines += ['', 'train_task_prior 仅根据训练集各任务的四个正确率做诊断性常数预测，不用校准标签拟合；它不是建议部署的按数据集 ID 路由器。', '',
        '| 种子 | 预测方差的第一主成分占比 | 各路同向平移占比 | 任务均值间差异占比 |', '|---|---:|---:|---:|']
    for seed in (579, 580, 581):
        m = result['predictors'][f'prompt_s{seed}']
        lines.append(f"| {seed} | {m['first_pc_variance_fraction']:.2%} | {m['same_shift_variance_fraction']:.2%} | {m['between_task_variance_fraction']:.2%} |")
    lines += ['', '第一主成分高表示四路预测主要沿同一方向变化；各路同向平移项在差值中会抵消。任务均值间差异占比是按任务分组的方差分解，并不证明模型显式使用了任务标签。', '',
        '## 监督信息与任务差异', '', '| 分区 | 全部答对 | 全部答错 | 正确性不同 | 总题数 |', '|---|---:|---:|---:|---:|']
    for split, m in result['splits'].items():
        lines.append(f"| {split} | {m['all_correct']} | {m['all_wrong']} | {m['mixed_correctness']} | {m['records']} |")
    lines += ['', '对固定一对组合，正确性相同的题不能提供“哪一个更准”的直接证据，但仍能监督差值接近零，并且多剪可以节约时间。不能只在不一致题上做二分类而忽略不一致的发生概率。', '',
        '| 任务 | 训练 K12/K16/K20/K24 正确率 | 校准 K12/K16/K20/K24 正确率 |', '|---|---|---|']
    for task in sorted(set(tasks['train'])):
        text = lambda split: ' / '.join(f'{v:.2%}' for v in result['splits'][split]['per_task_accuracy'][task])
        lines.append(f'| {task} | {text("train")} | {text("calibration")} |')
    lines += ['', '## 建议的小规模改动', '',
        '1. 保留全文输入，先做全 token 均值池化和二阶统计，再接正则化线性或小 MLP；去掉逐 token 两层 Transformer，可减少参数、训练方差和路由开销。不得截断前 128 token。',
        '2. 直接监督相对正确性：对四路目标减去每题均值，或训练相对 K12 的正确性差值（取值 -1/0/+1）；必要时采用 gain/loss/tie 三分类的 P(gain)-P(loss)，避免只优化共同题目难度。',
        '3. 校准时比较相对损益预测、差值误差和相同准确率下的估计成本，不再只依据整体 BCE 选模型。所有候选、超参数和阈值必须在 train/cal 上确定，再冻结并测留出。',
        '4. 保留全局常数、只看长度、静态回退和各任务分析。先用已有标签验证方向；若增大数据量，应优先从训练来源补充，而不是吸收留出。', '',
        '上述为基于 train/cal 的诊断和改进方向，不能据此宣称新模型能加速或提高留出准确率；仍需端到端计时。', '',
        f'[可复现诊断 JSON]({JSON_OUT})', f'[诊断程序]({Path(__file__).resolve()})']
    with REPORT_OUT.open('x') as stream:
        stream.write('\n'.join(lines) + '\n')
    print(json.dumps({'report': str(REPORT_OUT), 'output': str(JSON_OUT),
        'predictors': {k: {'bce': v['bce'], 'auc12': v['route_auc'][0], 'paired12_16': v['pairs'][0]['discordant_gain_auc']} for k, v in result['predictors'].items()}}, indent=2))


if __name__ == '__main__':
    main()
