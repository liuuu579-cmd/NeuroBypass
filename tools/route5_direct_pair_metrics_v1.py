"""Train/calibration diagnostics for a direct two-route correctness predictor.

Positive delta always means that the alternative improves correctness over the
baseline. Fixed coverage rankings and matched-rate random expectations are
retrospective diagnostics, not independently deployable routing policies. This
module performs no file I/O and does not import GPU or training libraries.
"""
import math

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def binary_auc(labels, scores):
    """Mann-Whitney AUC with half credit for exact score ties; null if undefined."""
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    require(labels.ndim == scores.ndim == 1 and len(labels) == len(scores),
            'AUC labels/scores must be equal-length vectors')
    require(np.isin(labels, (0, 1)).all() and np.isfinite(scores).all(), 'Invalid AUC input')
    positives, negatives = int(labels.sum()), int(len(labels) - labels.sum())
    if not positives or not negatives:
        return None
    order = np.argsort(scores, kind='stable')
    sorted_scores, sorted_labels = scores[order], labels[order]
    positive_rank_sum, start = 0.0, 0
    while start < len(order):
        end = start + 1
        while end < len(order) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        mean_one_based_rank = (start + 1 + end) / 2.0
        positive_rank_sum += mean_one_based_rank * int(sorted_labels[start:end].sum())
        start = end
    return float((positive_rank_sum - positives * (positives + 1) / 2.0)
                 / (positives * negatives))


def change_counts(delta):
    return {'gain': int((delta == 1).sum()), 'loss': int((delta == -1).sum()),
            'tie': int((delta == 0).sum())}


def expected_metrics(base_correct, expected_change, records):
    expected_correct = float(base_correct + expected_change)
    return {'expected_correct_count': expected_correct,
            'expected_accuracy': expected_correct / records,
            'expected_accuracy_percent': 100.0 * expected_correct / records,
            'expected_delta_pp': 100.0 * float(expected_change) / records}


def coverage_metrics(base, delta, score, baseline_k, alternative_k, tasks):
    """Rank once; each budget switches exactly floor(n*fraction) inputs."""
    n = len(delta)
    order = np.argsort(-score, kind='stable')
    baseline_count = int(base.sum())
    result = []
    for numerator in (1, 2, 3):
        count = n * numerator // 10
        selected = np.zeros(n, dtype=bool)
        selected[order[:count]] = True
        change = int(delta[selected].sum())
        correct_count = baseline_count + change
        within_task_change = 0.0
        selected_by_task = {}
        for task in sorted(set(tasks.tolist())):
            mask = tasks == task
            size, switched = int(mask.sum()), int((mask & selected).sum())
            task_delta = delta[mask]
            task_change = int(delta[mask & selected].sum())
            task_correct = int(base[mask].sum()) + task_change
            expected_change = switched * float(task_delta.mean())
            within_task_change += expected_change
            selected_by_task[task] = {
                'records': size, 'switched': switched, 'actual_fraction': switched / size,
                'correct_count': task_correct, 'accuracy': task_correct / size,
                'accuracy_percent': 100.0 * task_correct / size,
                'delta_pp': 100.0 * task_change / size,
                'selected_change_counts': change_counts(delta[mask & selected]),
                'mean_k': float(np.where(selected[mask], alternative_k, baseline_k).mean()),
                'matched_rate_random': expected_metrics(int(base[mask].sum()), expected_change, size)}
        global_random = expected_metrics(baseline_count, count * float(delta.mean()), n)
        task_random = expected_metrics(baseline_count, within_task_change, n)
        result.append({
            'target_fraction': numerator / 10.0, 'switched': count,
            'actual_fraction': count / n,
            'correct_count': correct_count, 'accuracy': correct_count / n,
            'accuracy_percent': 100.0 * correct_count / n,
            'delta_pp': 100.0 * change / n,
            'selected_change_counts': change_counts(delta[selected]),
            'mean_k': float(np.where(selected, alternative_k, baseline_k).mean()),
            'global_matched_rate_random': global_random,
            'within_task_matched_rate_random': task_random,
            'excess_delta_pp_over_global_random': 100.0 * change / n - global_random['expected_delta_pp'],
            'excess_delta_pp_over_within_task_random': 100.0 * change / n - task_random['expected_delta_pp'],
            'per_task': selected_by_task,
            'diagnostic_only': True,
            'coverage_rule': 'Exactly floor(n * fraction); descending predicted delta; input order breaks exact score ties',
            'random_expectation_rule': 'Uniform switches at the same count, globally or separately at observed task-specific counts; requires evaluation labels for the diagnostic expectation, not a deployable policy'})
    return result


def diagnostics(base, alternative, scores, baseline_k, alternative_k, tasks, reference_delta):
    delta = alternative - base
    unequal = delta != 0
    n = len(delta)
    output = {
        'records': n, 'change_counts': change_counts(delta),
        'mean_observed_delta': float(delta.mean()),
        'baseline_correct_count': int(base.sum()),
        'baseline_accuracy': float(base.mean()),
        'baseline_accuracy_percent': float(100.0 * base.mean()),
        'alternative_correct_count': int(alternative.sum()),
        'alternative_accuracy': float(alternative.mean()),
        'alternative_accuracy_percent': float(100.0 * alternative.mean()),
        'all_switch_delta_pp': float(100.0 * delta.mean()),
        'expected_delta_mse': float(np.mean((scores - delta) ** 2)),
        'gain_vs_loss_auc': binary_auc((delta[unequal] == 1).astype(int), scores[unequal]),
        'gain_vs_loss_records': int(unequal.sum()),
        'harm_vs_rest_auc': binary_auc((delta == -1).astype(int), -scores),
        'harm_vs_rest_records': n,
        'reference_delta': reference_delta,
        'constant_reference_mse': None if reference_delta is None
                                  else float(np.mean((reference_delta - delta) ** 2)),
        'top_delta_coverage': coverage_metrics(base, delta, scores, baseline_k, alternative_k, tasks)}
    return output


def summarize_predictions(rows, delta_scores, baseline_index=0, alternative_index=1,
                          reference_delta=None):
    """Summarize paired predictions using only explicitly provided train/cal rows.

    ``rows`` must contain ``split``, ``task``, binary ``correct`` vectors, and
    ``routes`` entries with fixed index/K metadata. ``delta_scores`` estimates
    E[correct(alternative) - correct(baseline) | prompt]. A caller may supply a
    training-only prior as ``reference_delta``; this function never fits it.

    Top-level coverages rank all supplied rows. ``per_task`` repeats the same
    diagnostics while independently ranking within each task; it is not the
    task decomposition of a global policy. The latter appears inside each
    top-level coverage's ``per_task`` field. No sample identifiers are returned.
    """
    rows = list(rows)
    require(len(rows) > 0, 'Empty diagnostic partition')
    require(isinstance(baseline_index, (int, np.integer))
            and isinstance(alternative_index, (int, np.integer))
            and baseline_index >= 0 and alternative_index >= 0
            and baseline_index != alternative_index, 'Invalid pair indices')
    baseline_index, alternative_index = int(baseline_index), int(alternative_index)
    require(all(row.get('split') in ('train', 'calibration') for row in rows),
            'Only train/calibration rows are permitted')
    scores = np.asarray(delta_scores, dtype=float)
    require(scores.shape == (len(rows),) and np.isfinite(scores).all(),
            'Prediction shape or finiteness mismatch')
    if reference_delta is not None:
        require(np.ndim(reference_delta) == 0 and math.isfinite(float(reference_delta)),
                'Reference delta must be a finite scalar')
        reference_delta = float(reference_delta)
    max_index = max(baseline_index, alternative_index)
    pair_k = None
    target = []
    for row in rows:
        require(isinstance(row.get('task'), str) and row['task'], 'Missing task name')
        correct = np.asarray(row['correct'])
        require(correct.ndim == 1 and len(correct) > max_index
                and np.isin(correct, (0, 1)).all(), 'Correctness must be a binary route vector')
        route_map = {int(route['index']): route for route in row['routes']}
        require(len(route_map) == len(row['routes']) and baseline_index in route_map
                and alternative_index in route_map, 'Missing or duplicate route metadata')
        current_k = (route_map[baseline_index]['k'], route_map[alternative_index]['k'])
        require(all(isinstance(k, (int, np.integer)) and k >= 0 for k in current_k),
                'Skip counts must be nonnegative integers')
        current_k = tuple(int(k) for k in current_k)
        if pair_k is None:
            pair_k = current_k
        require(current_k == pair_k, 'Route skip counts changed between rows')
        for index in (baseline_index, alternative_index):
            if 'correct' in route_map[index]:
                require(route_map[index]['correct'] == correct[index], 'Route correctness metadata mismatch')
        target.append((int(correct[baseline_index]), int(correct[alternative_index])))
    target = np.asarray(target, dtype=int)
    tasks = np.asarray([row['task'] for row in rows])
    result = diagnostics(target[:, 0], target[:, 1], scores, *pair_k, tasks, reference_delta)
    result.update({
        'baseline_index': baseline_index, 'alternative_index': alternative_index,
        'baseline_k': pair_k[0], 'alternative_k': pair_k[1],
        'partitions': sorted({row['split'] for row in rows}),
        'delta_definition': 'correct[alternative_index] - correct[baseline_index]; gain=+1, loss=-1, tie=0',
        'auc_definition': 'Gain-versus-loss excludes ties and uses predicted delta; harm-versus-rest includes ties as rest and uses negative predicted delta; exact score ties receive half credit; undefined AUC is null',
        'mse_definition': 'Mean squared error of predicted expected delta against observed paired correctness difference; optional constant prior is supplied by caller, not estimated here',
        'diagnostic_only': True,
        'per_task_ranking': 'Each task-level summary independently ranks that task; global-policy task allocations are under top_delta_coverage[*].per_task',
        'per_task': {}})
    for task in sorted(set(tasks.tolist())):
        mask = tasks == task
        result['per_task'][task] = diagnostics(target[mask, 0], target[mask, 1], scores[mask],
                                              *pair_k, tasks[mask], reference_delta)
    return result


def synthetic_checks():
    """Explicit opt-in CPU checks; never run automatically on import."""
    def row(delta, task='synthetic', split='train'):
        correct = [0, 1] if delta == 1 else [1, 0] if delta == -1 else [1, 1]
        return {'split': split, 'task': task, 'correct': correct,
                'routes': [{'index': 0, 'k': 12}, {'index': 1, 'k': 16}]}

    rows = [row(1, 'a')] + [row(0, 'a') for _ in range(3)]
    rows += [row(-1, 'b')] + [row(0, 'b') for _ in range(5)]
    scores = [1.0] + [0.0] * 3 + [-1.0] + [0.0] * 5
    result = summarize_predictions(rows, scores, reference_delta=0.0)
    require(result['expected_delta_mse'] == 0.0, 'Synthetic signed MSE failed')
    require(result['gain_vs_loss_auc'] == 1.0 and result['harm_vs_rest_auc'] == 1.0,
            'Synthetic AUC sign failed')
    require(result['constant_reference_mse'] == .2, 'Synthetic prior MSE failed')
    require([r['switched'] for r in result['top_delta_coverage']] == [1, 2, 3],
            'Synthetic coverage budgets failed')
    first = result['top_delta_coverage'][0]
    require(first['correct_count'] == 10 and first['delta_pp'] == 10.0 and first['mean_k'] == 12.4,
            'Synthetic switched accuracy or K failed')
    require(first['global_matched_rate_random']['expected_delta_pp'] == 0.0
            and first['within_task_matched_rate_random']['expected_delta_pp'] == 2.5,
            'Synthetic matched-rate expectations failed')
    require(result['per_task']['a']['gain_vs_loss_auc'] is None,
            'Synthetic one-class AUC must be null')
    reversed_result = summarize_predictions(rows, [-value for value in scores])
    require(reversed_result['gain_vs_loss_auc'] == 0.0
            and reversed_result['harm_vs_rest_auc'] == 0.0, 'Synthetic reversed sign failed')
    tied = summarize_predictions(rows, [0.0] * 10)
    require(tied['gain_vs_loss_auc'] == .5 and tied['harm_vs_rest_auc'] == .5,
            'Synthetic AUC tie credit failed')
    require(tied['top_delta_coverage'][0]['selected_change_counts']['gain'] == 1,
            'Synthetic stable input-order tie break failed')
    tiny = summarize_predictions(rows[:3], [0.0] * 3)
    require([r['switched'] for r in tiny['top_delta_coverage']] == [0, 0, 0],
            'Synthetic exact floor boundary failed')
    boundary = summarize_predictions(rows[:4], [0.0] * 4)
    require([r['switched'] for r in boundary['top_delta_coverage']] == [0, 0, 1],
            'Synthetic 30-percent boundary failed')
    require(tiny['constant_reference_mse'] is None, 'Synthetic optional prior failed')
    bad_inputs = [([row(0, split='holdout')], [0.0]),
                  ([row(0)], [float('nan')]), ([row(0)], []), ([], [])]
    for bad_rows, bad_scores in bad_inputs:
        try:
            summarize_predictions(bad_rows, bad_scores)
        except ValueError:
            pass
        else:
            raise AssertionError('Synthetic invalid input was accepted')
    return {'passed': True, 'signed_delta_and_mse': True, 'auc_sign_and_ties': True,
            'exact_floor_coverage': True, 'stable_score_ties': True,
            'matched_rate_random_expectations': True, 'holdout_and_bad_input_rejected': True,
            'real_data_read': False}
