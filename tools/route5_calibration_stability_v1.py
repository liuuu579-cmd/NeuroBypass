"""Read-only Stage34 train/calibration stability diagnostic; no holdout access.

The 100 stratified half splits overlap and are descriptive, not independent tests.
No checkpoint, deployed policy, or frozen threshold is selected by this program.
"""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'

import hashlib
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / 'runs/stage34_light_router_20261123_01'
LABELS = ROOT / 'runs/stage33_route5_accuracy_20261116_03_router_main'
OUT = ROOT / 'runs/stage36_calibration_stability_20261207_01'
REPORT = ROOT / 'analysis/STAGE36_CALIBRATION_STABILITY_20261207.zh-CN.md'
ARMS = ('light_bce', 'light_pairwise')
KS = (12, 16, 20, 24)
LAMBDAS = [0.] + np.geomspace(1e-4, 100., 81).tolist()
SEEDS = tuple(range(360579, 360679))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def load(path):
    return json.loads(Path(path).read_text())


def auc(target, score):
    positive, negative = score[target == 1], score[target == 0]
    if not len(positive) or not len(negative):
        return None
    return float(((positive[:, None] > negative[None, :]) +
                  .5 * (positive[:, None] == negative[None, :])).mean())


def pair_diagnostics(y, scores):
    result = []
    for i in range(4):
        for j in range(i + 1, 4):
            delta = y[:, j] - y[:, i]
            predicted = scores[:, j] - scores[:, i]
            discordant = delta != 0
            result.append({'from_k': KS[i], 'to_k': KS[j],
                'gain': int((delta == 1).sum()), 'loss': int((delta == -1).sum()),
                'tie': int((delta == 0).sum()),
                'gain_vs_loss_auc': auc((delta[discordant] == 1).astype(int), predicted[discordant]),
                'loss_vs_other_auc': auc((delta == -1).astype(int), -predicted),
                'relative_mse': float(np.mean((delta - predicted)**2))})
    return result


def actions(scores, costs, policy):
    if policy['kind'] == 'static':
        return np.full(len(scores), policy['static_route_index'], dtype=int)
    return (scores - policy['lambda'] * costs / policy['reference_cost_seconds']).argmax(1)


def metrics(y, costs, chosen, ref, overhead, kind, tasks):
    n = len(y)
    accuracy = float(y[np.arange(n), chosen].mean())
    seconds = float(costs[np.arange(n), chosen].sum()) + (n * overhead if kind == 'router' else 0.)
    counts = np.bincount(chosen, minlength=4)
    # Exact expectation under a uniformly shuffled assignment with identical route counts.
    global_random_accuracy = float((counts / n) @ y.mean(0))
    task_random_accuracy = 0.
    for task in sorted(set(tasks)):
        mask = tasks == task
        task_random_accuracy += float(np.bincount(chosen[mask], minlength=4) @ y[mask].mean(0)) / n
    difference = 100 * (accuracy - float(y[:, ref].mean()))
    change = 100 * (seconds / float(costs[:, ref].sum()) - 1)
    return {'records': n, 'accuracy_percent': 100 * accuracy,
        'accuracy_delta_pp': difference, 'estimated_seconds': seconds,
        'estimated_time_change_percent': change,
        'route_counts': counts.tolist(), 'mean_k': float(counts @ np.array(KS) / n),
        'accuracy_minus_global_matched_rate_random_pp': 100 * (accuracy - global_random_accuracy),
        'accuracy_minus_task_matched_rate_random_pp': 100 * (accuracy - task_random_accuracy),
        'violates_1pp_constraint': bool(difference < -1 - 1e-10),
        'point_goal': bool(kind == 'router' and np.count_nonzero(counts) > 1 and
                           change < 0 and difference >= -1 - 1e-10)}


def select(scores, y, costs, tasks, ref, overhead):
    reference = float(costs[:, ref].mean())
    candidates = [{'kind': 'router', 'lambda': value, 'reference_cost_seconds': reference}
                  for value in LAMBDAS]
    candidates += [{'kind': 'static', 'lambda': None, 'static_route_index': i,
                    'reference_cost_seconds': reference} for i in range(4)]
    feasible = []
    for policy in candidates:
        chosen = actions(scores, costs, policy)
        accuracy = float(y[np.arange(len(y)), chosen].mean())
        if accuracy + 1e-12 < y[:, ref].mean() - .01:
            continue
        seconds = float(costs[np.arange(len(y)), chosen].sum()) + (len(y) * overhead if policy['kind'] == 'router' else 0)
        feasible.append((seconds, -accuracy, policy['kind'] != 'static', policy['lambda'] or 0., policy))
    return min(feasible, key=lambda item: item[:4])[-1]


def distribution(values):
    a = np.asarray(values, dtype=float)
    return {'mean': float(a.mean()), 'median': float(np.median(a)),
        'p05': float(np.quantile(a, .05)), 'p95': float(np.quantile(a, .95)),
        'min': float(a.min()), 'max': float(a.max())}


def checks():
    assert auc(np.array([0, 1]), np.array([0., 1.])) == 1
    assert auc(np.array([0, 1]), np.array([1., 1.])) == .5
    y = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)
    costs = np.tile([4., 3., 2., 1.], (2, 1))
    m = metrics(y, costs, np.array([0, 1]), 0, 0., 'router', np.array(['a', 'a']))
    assert m['accuracy_minus_global_matched_rate_random_pp'] == 50.
    assert m['accuracy_minus_task_matched_rate_random_pp'] == 50.
    m = metrics(y, costs, np.array([0, 0]), 0, 0., 'static', np.array(['a', 'a']))
    assert not m['point_goal'] and m['accuracy_delta_pp'] == 0
    return {'auc_sign_and_ties': True, 'matched_rate_expectation': True,
            'static_fallback_not_dynamic_success': True}


def main():
    available = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, available[:2])
    OUT.mkdir(exist_ok=False)
    assert not REPORT.exists()
    source_hash = sha256(__file__)
    paths = [OLD / 'frozen_policies.json']
    paths += [LABELS / f'private_{split}_labels.jsonl' for split in ('train', 'calibration')]
    paths += [OLD / 'light' / f'private_{arm}_predictions.json' for arm in ARMS]
    hashes = {str(path): sha256(path) for path in paths}
    save(OUT / 'protocol.json', {'source_sha256': source_hash, 'input_sha256': hashes,
        'cpus': sorted(os.sched_getaffinity(0)), 'threads': 1, 'gpu_usage': False,
        'seeds': SEEDS, 'split': '100 task-stratified random 50/50 splits of existing calibration; one direction per seed',
        'lambda_grid': LAMBDAS, 'references': [12, 16], 'accuracy_tolerance_pp': 1,
        'selection': 'Exact Stage34 minimum estimated cost plus frozen measured training router overhead subject to empirical 1 pp constraint; four static fallbacks',
        'holdout_access': False, 'deployment_selection': False,
        'limitations': ['Calibrations halves are overlapping, not independent test sets.',
            'Router checkpoint family already developed on these data; this is a diagnostic.',
            'All times are train-profile estimates plus frozen route overhead, not new end-to-end measurements.',
            'Random route-rate controls are exact expectations for diagnostic comparison, not runnable policies selected for deployment.'],
        'created_unix': time.time()})
    labels = {split: [json.loads(line) for line in (LABELS / f'private_{split}_labels.jsonl').open()]
              for split in ('train', 'calibration')}
    ids = {}
    for split, rows in labels.items():
        assert all(row['split'] == split for row in rows)
        ids[split] = [row['global_id'] for row in rows]
        assert len(ids[split]) == len(set(ids[split]))
    assert not set(ids['train']) & set(ids['calibration'])
    assert len(labels['train']) == 1536 and len(labels['calibration']) == 384
    frozen = load(OLD / 'frozen_policies.json')
    assert tuple(route['k'] for route in frozen['routes']) == KS
    results, diagnostics, replay = [], {}, []
    for arm in ARMS:
        saved = load(OLD / 'light' / f'private_{arm}_predictions.json')
        scores = {}
        diagnostics[arm] = {}
        for split in ('train', 'calibration'):
            assert saved[f'{split}_ids'] == ids[split]
            scores[split] = np.asarray(saved[f'{split}_scores'], dtype=float)
            assert scores[split].shape == (len(labels[split]), 4) and np.isfinite(scores[split]).all()
            y = np.asarray([row['correct'] for row in labels[split]], dtype=float)
            diagnostics[arm][split] = pair_diagnostics(y, scores[split])
        rows = labels['calibration']
        y = np.asarray([row['correct'] for row in rows], dtype=float)
        tasks = np.asarray([row['task'] for row in rows])
        for ref in (0, 1):
            old_policy, = [p for p in frozen['policies'] if p['arm'] == arm and p['reference_route_index'] == ref]
            profile = old_policy['cost_profile']
            assert set(profile['training_ids']) == set(ids['train'])
            costs = np.asarray(profile['cost_seconds'])[np.searchsorted(profile['cuts'], [r['prompt_tokens'] for r in rows], side='right')]
            overhead = old_policy['train_routing_seconds_per_request']
            chosen = actions(scores['calibration'], costs, old_policy)
            old_actions = np.asarray([old_policy['calibration_actions'][identity] for identity in ids['calibration']])
            replay.append({'arm': arm, 'reference_k': KS[ref],
                'saved_cpu_vs_frozen_gpu_action_mismatches': int((chosen != old_actions).sum()),
                'metrics': metrics(y, costs, chosen, ref, overhead, old_policy['kind'], tasks)})
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                fit, check = [], []
                for task in sorted(set(tasks)):
                    order = rng.permutation(np.flatnonzero(tasks == task))
                    fit.extend(order[:len(order)//2]); check.extend(order[len(order)//2:])
                fit, check = np.array(fit), np.array(check)
                policy = select(scores['calibration'][fit], y[fit], costs[fit], tasks[fit], ref, overhead)
                result = {'arm': arm, 'reference_k': KS[ref], 'seed': seed, 'selected': policy,
                    'selection_ids_sha256': hashlib.sha256('\n'.join(ids['calibration'][i] for i in fit).encode()).hexdigest(),
                    'check_ids_sha256': hashlib.sha256('\n'.join(ids['calibration'][i] for i in check).encode()).hexdigest()}
                for name, ix in (('selection', fit), ('check', check)):
                    selected = actions(scores['calibration'][ix], costs[ix], policy)
                    result[name] = metrics(y[ix], costs[ix], selected, ref, overhead, policy['kind'], tasks[ix])
                results.append(result)
    groups = []
    keys = ('accuracy_delta_pp', 'estimated_time_change_percent',
            'accuracy_minus_global_matched_rate_random_pp', 'accuracy_minus_task_matched_rate_random_pp')
    for arm in ARMS:
        for ref in (12, 16):
            group = [r for r in results if r['arm'] == arm and r['reference_k'] == ref]
            dynamic = [r for r in group if r['selected']['kind'] == 'router']
            entry = {'arm': arm, 'reference_k': ref, 'splits': len(group),
                'static_fallback_splits': len(group) - len(dynamic),
                'check_constraint_violations': sum(r['check']['violates_1pp_constraint'] for r in group),
                'check_dynamic_point_goals': sum(r['check']['point_goal'] for r in group),
                'all_splits': {key: distribution([r['check'][key] for r in group]) for key in keys},
                'dynamic_splits_only': {key: distribution([r['check'][key] for r in dynamic]) for key in keys} if dynamic else None,
                'accuracy_optimism_pp': distribution([r['selection']['accuracy_delta_pp'] - r['check']['accuracy_delta_pp'] for r in group]),
                'selected_policy_counts': {}}
            for row in group:
                p = row['selected']
                key = 'static_K' + str(KS[p['static_route_index']]) if p['kind'] == 'static' else 'lambda_' + format(p['lambda'], '.12g')
                entry['selected_policy_counts'][key] = entry['selected_policy_counts'].get(key, 0) + 1
            groups.append(entry)
    verification = {'self_checks': checks(), 'all_input_hashes_preserved': all(sha256(p) == h for p, h in hashes.items()),
        'source_hash_preserved': sha256(__file__) == source_hash, 'holdout_access': False,
        'gpu_usage': False, 'deployed_policy_changed': False}
    assert verification['all_input_hashes_preserved'] and verification['source_hash_preserved']
    save(OUT / 'private_split_results.json', results)
    summary = {'groups': groups, 'pair_diagnostics': diagnostics, 'frozen_calibration_replay': replay,
               'verification': verification, 'completed_unix': time.time()}
    save(OUT / 'summary.json', summary)
    lines = ['# Stage36：校准稳定性诊断', '',
        '只读取 Stage34 保存的训练/校准预测与标签，没有读取留出逐题结果，没有重训或选择新部署策略。使用 2 个 CPU 核心、单线程，不使用 GPU。', '',
        '现有训练为 1536 题，校准为 384 题。每次按任务分层将校准集分为 192/192 题，在前半按原流程从 82 个 lambda 与 4 个静态方案中选择，再在后半计算准确率与成本估计；固定运行 100 个种子。各次划分重叠，比例和分位数只描述稳定性，不能当作 100 次独立检验。', '',
        '所有时间均为训练集成本模型加原训练提示词实测路由开销的估计，不是本次端到端实测。相同路由比例随机对照是随机置换路由分配的精确期望；任务内对照保留每项任务的路由比例，仅作诊断。', '',
        '| 模型 | 静态参考 | 静态回退 /100 | 检查半集违反 1pp /100 | 检查半集动态点达标 /100 | 检查准确率差中位数 [P5,P95] /pp | 估计耗时变化中位数 /% |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for group in groups:
        a = group['all_splits']['accuracy_delta_pp']; t = group['all_splits']['estimated_time_change_percent']
        lines.append(f"| {group['arm']} | K{group['reference_k']} | {group['static_fallback_splits']} | {group['check_constraint_violations']} | {group['check_dynamic_point_goals']} | {a['median']:+.2f} [{a['p05']:+.2f},{a['p95']:+.2f}] | {t['median']:+.2f} |")
    lines += ['', '点达标同时要求实际多组合路由、估计更快和准确率下降最多 1pp；静态回退不计动态收益。192 题上 1pp 小于两题，说明小校准分区对少量答案翻转敏感。', '',
        '| 模型 | 分区 | K12→K16 gain/loss AUC | gain/loss/tie 题数 | K12→K24 gain/loss AUC |',
        '|---|---|---:|---:|---:|']
    for arm in ARMS:
        for split in ('train', 'calibration'):
            pair = diagnostics[arm][split][0]; wide = diagnostics[arm][split][2]
            lines.append(f"| {arm} | {split} | {pair['gain_vs_loss_auc']:.4f} | {pair['gain']}/{pair['loss']}/{pair['tie']} | {wide['gain_vs_loss_auc']:.4f} |")
    lines += ['', '训练 AUC 是拟合内指标；校准 AUC 只衡量排序，不直接保证部署准确率。完整六组 pair AUC、损失识别 AUC、随机对照、阈值分布和逐次划分结果见运行目录。', '',
        '| 模型 | 参考 | 选择动态的次数 | 检查准确率相对全局等比例随机平均差 /pp | 相对任务内等比例随机平均差 /pp |',
        '|---|---:|---:|---:|---:|']
    for group in groups:
        values = group['dynamic_splits_only']
        if values:
            global_gain = values['accuracy_minus_global_matched_rate_random_pp']['mean']
            task_gain = values['accuracy_minus_task_matched_rate_random_pp']['mean']
            lines.append(f"| {group['arm']} | K{group['reference_k']} | {100-group['static_fallback_splits']} | {global_gain:+.3f} | {task_gain:+.3f} |")
        else:
            lines.append(f"| {group['arm']} | K{group['reference_k']} | 0 | — | — |")
    lines += ['', '后续受控实验应先保持轻量模型、全文观察、四组合库和推理方式一致，只扩大独立训练/校准数据，保留新的未见评测分区。这样可以区分样本量不足与架构上限；本诊断不替代新的端到端测量，也不能保证扩容后获益。', '',
        f'[诊断 JSON]({OUT}/summary.json)', f'[程序]({Path(__file__).resolve()})', '']
    with REPORT.open('x') as stream:
        stream.write('\n'.join(lines))
    save(OUT / 'verification.json', {**verification, 'passed': True,
        'summary_sha256': sha256(OUT / 'summary.json'), 'report_sha256': sha256(REPORT)})
    print(json.dumps({'passed': True, 'run': str(OUT), 'report': str(REPORT), 'groups': groups}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
