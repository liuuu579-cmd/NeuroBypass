"""Stage39 continuous-margin supervision for the unchanged six-pair head.

For each task, a single scale is fitted from absolute gold margins across all
four routes in the current training fold. A sigmoid turns those margins into
smooth surrogate scores q. Pair weights are loss=q_i(1-q_j),
gain=(1-q_i)q_j, and tie=1-loss-gain. They are constructed supervision weights,
not claims about true joint correctness probabilities or calibrated accuracy.

Task identity is used only to normalize offline supervision units: PIQA and
HellaSwag have normalized primary scores, whereas WinoGrande has raw primary
scores. It is never a feature required by the deployed router. The caller
keeps PCA, model family, training folds and actual-correctness CV criteria fixed.
This module performs no file I/O, training run, or GPU work on import.
"""
import os
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax

from route5_light_router_v1 import PAIRS, STRENGTHS, head_scores


TASKS = ('hellaswag', 'piqa', 'winogrande')
KS = (12, 16, 20, 24)
SCALE_FLOOR = 1e-6


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_margins(rows):
    """Return [N,4] margins after checking train/cal and route-score metadata.

    A nonzero gold-minus-best-rival margin must agree with correctness. For
    exact zero, correctness also depends on the recorded argmax tie breaker.
    Each route must admit a common gold-option index consistent with its
    primary scores, margin, prediction and correctness. Gold need not be
    explicitly present in the cached label row.
    """
    rows = list(rows)
    require(len(rows) > 0, 'No margin rows')
    result = []
    for row in rows:
        require(row.get('split') in ('train', 'calibration'), 'Only train/calibration margins are permitted')
        require(row.get('task') in TASKS, 'Unknown primary-score task')
        correct = np.asarray(row.get('correct'))
        require(correct.shape == (4,) and np.isin(correct, (0, 1)).all(), 'Wrong four-route correctness vector')
        routes = row.get('routes', [])
        require(len(routes) == 4, 'Expected four route records')
        margins, gold_candidates, options = [], None, None
        for index, route in enumerate(routes):
            require(route.get('index') == index and route.get('k') == KS[index], 'Route order or K differs')
            require(route.get('correct') == int(correct[index]), 'Route correctness differs from row target')
            values = np.asarray(route.get('primary_scores'), dtype=np.float64)
            require(values.ndim == 1 and len(values) >= 2 and np.isfinite(values).all(), 'Invalid primary option scores')
            if options is None:
                options = len(values)
                gold_candidates = set(range(options))
            require(len(values) == options, 'Option count differs between routes')
            if 'options' in row:
                require(row['options'] == options, 'Row option count differs from scores')
            prediction = int(np.argmax(values))
            require(route.get('prediction') == prediction, 'Recorded prediction differs from primary argmax')
            margin = float(route.get('margin', np.nan))
            require(np.isfinite(margin), 'Margin is not finite')
            if margin != 0:
                require((margin > 0) == bool(correct[index]), 'Nonzero margin sign differs from correctness')
            candidates = set()
            for gold in range(options):
                rival = max(values[j] for j in range(options) if j != gold)
                implied = float(values[gold] - rival)
                if np.isclose(implied, margin, rtol=1e-10, atol=1e-10) and (prediction == gold) == bool(correct[index]):
                    candidates.add(gold)
            require(candidates, 'Margin cannot be reconstructed from primary scores')
            gold_candidates.intersection_update(candidates)
            margins.append(margin)
        require(gold_candidates, 'Routes imply incompatible gold-option indices')
        if row.get('gold') is not None:
            require(row['gold'] in gold_candidates, 'Explicit gold differs from route metadata')
        result.append(margins)
    return np.asarray(result, dtype=np.float64)


def margin_scales(rows):
    """One task scale shared by four routes; fit rows must all be training rows."""
    rows = list(rows)
    require(rows and all(row.get('split') == 'train' for row in rows),
        'Margin scales may only be fitted on current training-fold rows')
    margins = validate_margins(rows)
    tasks = np.asarray([row['task'] for row in rows])
    return {task: max(float(np.median(np.abs(margins[tasks == task]))), SCALE_FLOOR)
        for task in sorted(set(tasks.tolist()))}


def soft_pair_targets(rows, scales):
    """Return [N,6,3] loss/tie/gain weights from supplied training-fit scales."""
    rows = list(rows)
    margins = validate_margins(rows)
    require(isinstance(scales, dict), 'Expected task-to-training-scale mapping')
    for task in {row['task'] for row in rows}:
        require(task in scales and np.isfinite(scales[task]) and scales[task] >= SCALE_FLOOR,
            'Missing or invalid training margin scale')
    scale = np.asarray([scales[row['task']] for row in rows], dtype=np.float64)
    q = expit(margins / scale[:, None])
    targets = []
    for i, j in PAIRS:
        loss = q[:, i] * (1 - q[:, j])
        gain = (1 - q[:, i]) * q[:, j]
        tie = q[:, i] * q[:, j] + (1 - q[:, i]) * (1 - q[:, j])
        targets.append(np.stack((loss, tie, gain), axis=-1))
    return np.stack(targets, axis=1)


def hard_pair_targets(y):
    """Original one-hot loss/tie/gain target, with exactly the old pair order."""
    y = np.asarray(y)
    require(y.ndim == 2 and len(y) > 0 and y.shape[1] == 4 and np.isin(y, (0, 1)).all(),
        'Expected nonempty binary correctness [N,4]')
    labels = np.stack([y[:, j] - y[:, i] + 1 for i, j in PAIRS], axis=1).astype(int)
    return np.eye(3)[labels]


def fit_soft(z, targets, strength):
    """Fit the exact old six-pair CE objective to hard or soft target weights.

    Initialization, normalization over N*6, summed L2 on non-intercepts,
    optimizer tolerances and output shape match old fit_head(light_pairwise).
    Thus one-hot targets recover the historical model arithmetic.
    """
    z = np.asarray(z, dtype=np.float64)
    target = np.asarray(targets, dtype=np.float64)
    require(z.ndim == 2 and len(z) > 0 and z.shape[1] > 0 and np.isfinite(z).all(),
        'Expected finite [N,D] latent features')
    n, d = z.shape
    require(target.shape == (n, 6, 3) and np.isfinite(target).all()
        and (target >= 0).all() and (target <= 1).all()
        and np.allclose(target.sum(-1), 1., rtol=0, atol=1e-10), 'Invalid loss/tie/gain target simplex')
    require(np.isfinite(strength) and strength > 0, 'Expected positive finite regularization')
    design = np.column_stack((z, np.ones(n)))
    initial = np.zeros((d + 1, 18))
    prior = (target.sum(0) + .5) / (n + 1.5)
    initial[-1] = np.log(prior).reshape(-1)

    def objective(flat):
        weights = flat.reshape(d + 1, 18)
        logits = (design @ weights).reshape(n, 6, 3)
        loss = (logsumexp(logits, -1) - (target * logits).sum(-1)).mean()
        gradient = design.T @ (softmax(logits, -1) - target).reshape(n, 18) / (n * 6)
        loss += .5 * strength * np.sum(weights[:-1] ** 2)
        gradient[:-1] += strength * weights[:-1]
        return float(loss), gradient.ravel()

    result = minimize(objective, initial.ravel(), jac=True, method='L-BFGS-B',
        options={'maxiter': 300, 'ftol': 1e-10, 'gtol': 1e-6})
    if not np.isfinite(result.x).all() or not result.success:
        raise RuntimeError(f'Six-pair soft-label head did not converge: {result.message}')
    return result.x.reshape(d + 1, 18), {'converged': True, 'iterations': int(result.nit),
        'objective': float(result.fun), 'message': str(result.message)}


def checks():
    """Explicit synthetic CPU checks; no datasets, checkpoints or GPU access."""
    from copy import deepcopy
    from route5_light_router_v1 import fit_head

    def row(task, values, split='train'):
        routes = []
        correct = []
        for index, margin in enumerate(values):
            primary = [float(margin), 0.]
            prediction = int(np.argmax(primary))
            answer = int(prediction == 0)
            correct.append(answer)
            routes.append({'index': index, 'k': KS[index], 'primary_scores': primary,
                'prediction': prediction, 'correct': answer, 'margin': float(margin)})
        return {'split': split, 'task': task, 'gold': 0, 'options': 2,
            'correct': correct, 'routes': routes}

    rows = [row('piqa', [2., 1., -.5, -2.]), row('piqa', [.2, -.1, .4, -.3]),
        row('hellaswag', [4., 1., -1., -3.]), row('winogrande', [8., -2., 3., -4.])]
    margins = validate_margins(rows)
    scales = margin_scales(rows)
    assert scales['piqa'] == max(float(np.median(np.abs(margins[:2]))), SCALE_FLOOR)
    targets = soft_pair_targets(rows, scales)
    assert targets.shape == (4, 6, 3) and np.allclose(targets.sum(-1), 1., atol=1e-15)
    q = expit(margins / np.asarray([scales[r['task']] for r in rows])[:, None])
    expected = np.stack([q[:, j] - q[:, i] for i, j in PAIRS], axis=1)
    assert np.allclose(targets[:, :, 2] - targets[:, :, 0], expected, atol=1e-15)
    assert targets[0, 0, 0] > targets[0, 0, 2], 'Loss/gain sign is reversed'
    assert targets[1, 3, 2] > targets[1, 3, 0], 'Gain/loss sign is reversed'
    zero = row('piqa', [0., 0., 0., 0.])
    assert np.array_equal(validate_margins([zero]), np.zeros((1, 4)))
    assert margin_scales([zero])['piqa'] == SCALE_FLOOR
    calibration = deepcopy(rows)
    for item in calibration:
        item['split'] = 'calibration'
    assert np.array_equal(soft_pair_targets(calibration, scales), targets)
    rejected = {}
    for name, invalid, operation in (
        ('fit_calibration', calibration, margin_scales),
        ('holdout_margin', [{**rows[0], 'split': 'holdout'}], validate_margins)):
        try:
            operation(invalid)
        except ValueError:
            rejected[name] = True
        else:
            raise AssertionError(f'Accepted invalid {name}')
    bad = deepcopy(rows)
    bad[0]['routes'][0]['margin'] = -2.
    try:
        validate_margins(bad)
    except ValueError:
        rejected['nonzero_sign_mismatch'] = True
    else:
        raise AssertionError('Accepted inconsistent nonzero margin')
    bad = deepcopy(rows)
    bad[0]['routes'][0]['index'] = 1
    try:
        validate_margins(bad)
    except ValueError:
        rejected['route_metadata_mismatch'] = True
    else:
        raise AssertionError('Accepted inconsistent route metadata')

    rng = np.random.default_rng(390579)
    z = rng.normal(size=(48, 7))
    y = rng.integers(0, 2, size=(48, 4)).astype(float)
    onehot = hard_pair_targets(y)
    hard_new, status_new = fit_soft(z, onehot, .1)
    hard_old, status_old = fit_head(z, y, 'light_pairwise', .1)
    error = float(np.max(np.abs(hard_new - hard_old)))
    assert error <= 1e-10, error
    assert abs(status_new['objective'] - status_old['objective']) <= 1e-10
    assert np.allclose(head_scores(z, hard_new, 'light_pairwise'),
        head_scores(z, hard_old, 'light_pairwise'), atol=1e-10)
    soft_z = rng.normal(size=(len(rows), 3))
    fitted, status = fit_soft(soft_z, targets, .1)
    assert status['converged'] and np.isfinite(head_scores(soft_z, fitted, 'light_pairwise')).all()
    return {'passed': True, 'target_simplex_and_expected_delta': True,
        'margin_sign_and_metadata_consistent': True, 'zero_margin_ties_supported': True,
        'shared_task_scale_across_routes': True, 'training_only_scale_fit': True,
        'negative_cases_rejected': rejected, 'onehot_old_head_max_error': error,
        'onehot_original_objective_equivalent': True, 'soft_fit_converged': True}
