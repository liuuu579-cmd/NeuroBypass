"""Stage40 fixed-budget CPU gate for the K12/K16 static-route pair.

This module contains numerical functions only: callers supply fold-local
features, correctness differences, and measured training-row scoring times.
There is no dataset/checkpoint I/O, CLI, automatic fit, or CUDA initialization.
All returned fit metadata is JSON serializable. Importing does not run checks.

The primal Adam update and dual update use the same pre-update probabilities.
The dual update happens after Adam; checkpoints evaluate the updated weights
and multiplier. Checkpoint selection uses fitting rows only and HARD actions.
Timing metrics are estimates using a fixed 900 us router allowance, not a new
measurement of inference speed. A static fallback pays no routing allowance.
"""
import os

for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'

import math

import numpy as np


SEEDS = (579, 580, 581)
STEPS = 600
CHECKPOINT_STEPS = (0, 100, 200, 300, 400, 500, 600)
LEARNING_RATE = .02
WEIGHT_L2 = .001
LOSS_BUDGET = .005
ROUTER_SECONDS = .0009
THRESHOLD = .5
INITIAL_PROBABILITY = .05
INITIAL_BIAS = math.log(INITIAL_PROBABILITY / (1 - INITIAL_PROBABILITY))
DUAL_INITIAL = 1.
DUAL_RATE = 10.
DUAL_MAX = 100.


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _features(z):
    z = np.asarray(z, dtype=np.float64)
    require(z.ndim == 2 and len(z) > 0 and np.isfinite(z).all(),
        'Expected nonempty finite CPU feature matrix [N,D]; D=0 is allowed')
    return z


def _labels_times(d, times, n):
    d = np.asarray(d, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    require(d.shape == (n,) and np.isin(d, (-1, 0, 1)).all(),
        'Expected [N] correctness difference d=correct16-correct12 in {-1,0,1}')
    require(times.shape == (n, 2) and np.isfinite(times).all() and (times > 0).all(),
        'Expected positive finite measured seconds [N,2], ordered K12,K16')
    return d, times


def _sigmoid(logits):
    logits = np.asarray(logits, dtype=np.float64)
    result = np.empty_like(logits)
    positive = logits >= 0
    result[positive] = 1 / (1 + np.exp(-logits[positive]))
    exponent = np.exp(logits[~positive])
    result[~positive] = exponent / (1 + exponent)
    return result


def objective(z, weight, bias, d, times, dual):
    """Return the fixed soft objective and its analytic primal gradients.

    C is recomputed from exactly the supplied fitting rows. Negative measured
    savings are preserved. The intercept is unpenalized. The multiplier is a
    supplied scalar, never a differentiable/Adam parameter.
    """
    z = _features(z)
    d, times = _labels_times(d, times, len(z))
    weight = np.asarray(weight, dtype=np.float64)
    require(weight.shape == (z.shape[1],) and np.isfinite(weight).all(), 'Invalid weight vector')
    require(np.isfinite(bias), 'Bias must be finite')
    require(np.isfinite(dual) and 0 <= dual <= DUAL_MAX, 'Invalid dual multiplier')
    c = float(times[:, 0].mean())
    saving = (times[:, 0] - times[:, 1]) / c
    harm = -d
    probability = _sigmoid(z @ weight + float(bias))
    soft_loss = float(np.mean(probability * harm))
    soft_saving = float(np.mean(probability * saving))
    routing = ROUTER_SECONDS / c
    penalty = WEIGHT_L2 * float(weight @ weight) / 2
    violation = soft_loss - LOSS_BUDGET
    gradient_logits = probability * (1 - probability) * (-saving + dual * harm) / len(z)
    return {
        'value': float(routing - soft_saving + dual * violation + penalty),
        'normalizer_C': c,
        'routing_fraction': float(routing),
        'soft_saving_fraction': soft_saving,
        'soft_loss': soft_loss,
        'soft_feasible': bool(soft_loss <= LOSS_BUDGET),
        'constraint_violation': float(violation),
        'weight_penalty': float(penalty),
        'gradient_weight': (z.T @ gradient_logits + WEIGHT_L2 * weight).tolist(),
        'gradient_bias': float(gradient_logits.sum()),
    }


def hard_metrics(action, d, times, routing_seconds=ROUTER_SECONDS):
    """Evaluate a supplied binary hard policy, preserving negative savings.

    routing_seconds is paid on EVERY row, including rows choosing K12, whenever
    a dynamic gate runs. Pass zero only for a truly static fallback. This
    helper does not select a checkpoint and may evaluate validation rows.
    """
    action = np.asarray(action)
    require(action.ndim == 1 and len(action) > 0 and np.isin(action, (0, 1)).all(),
        'Expected nonempty binary hard actions [N]')
    d, times = _labels_times(d, times, len(action))
    require(np.isfinite(routing_seconds) and routing_seconds >= 0, 'Invalid routing cost')
    action = action.astype(np.int64)
    baseline = float(times[:, 0].sum())
    selected_saving = float(np.sum(action * (times[:, 0] - times[:, 1])))
    routing_total = float(len(action) * routing_seconds)
    estimated_total = baseline - selected_saving + routing_total
    net_correct = int(np.sum(action * d))
    coverage = float(action.mean())
    hard_loss = -net_correct / len(action)
    ratio = estimated_total / baseline
    return {
        'n': int(len(action)),
        'selected_k16': int(action.sum()),
        'coverage': coverage,
        'net_correct': net_correct,
        'accuracy_delta_pp': 100 * net_correct / len(action),
        'hard_loss': float(hard_loss),
        'hard_feasible': bool(hard_loss <= LOSS_BUDGET),
        'baseline_seconds': baseline,
        'estimated_total_seconds': float(estimated_total),
        'routing_total_seconds': routing_total,
        'routing_seconds_per_row': float(routing_seconds),
        'selected_saving_seconds_before_router': selected_saving,
        'J': float(ratio),
        'eligible': bool(hard_loss <= LOSS_BUDGET and 0 < coverage < 1 and ratio < 1),
    }


def predict_gate(z, fit):
    """Return {'action': int64[N], 'probability': float64[N]}.

    Fixed strict threshold: probability > .5 chooses K16; a tie chooses K12.
    A fallback bypasses the gate and returns effective probability/action zero.
    Its stored weights are a harmless placeholder, not an executed router.
    """
    z = _features(z)
    require(isinstance(fit, dict), 'Expected fitted gate mapping')
    weight = np.asarray(fit.get('weight'), dtype=np.float64)
    bias = fit.get('bias')
    require(weight.shape == (z.shape[1],) and np.isfinite(weight).all(),
        'Fitted weight does not match feature dimension')
    require(isinstance(bias, (int, float, np.number)) and np.isfinite(bias), 'Invalid fitted bias')
    require(isinstance(fit.get('fallback'), (bool, np.bool_)), 'Missing boolean fallback status')
    require(fit.get('threshold', THRESHOLD) == THRESHOLD, 'Deployment threshold cannot change')
    if fit['fallback']:
        probability = np.zeros(len(z), dtype=np.float64)
    else:
        probability = _sigmoid(z @ weight + float(bias))
    return {'action': (probability > THRESHOLD).astype(np.int64), 'probability': probability}


def _select_checkpoint(trace):
    eligible = [row for row in trace if row['eligible']]
    return min(eligible, key=lambda row: (row['J'], row['step'])) if eligible else None


def fit_gate(z, d, times, seed):
    """Fit 600 full-batch CPU float64 Adam steps; select on fitting rows only.

    Supports zero-dimensional features for the constant-gate control. Such a
    deterministic constant policy cannot use both routes, so it falls back
    under the same eligibility rule. The caller must never supply validation
    or calibration rows here. All seeds are fixed and must be retained.
    """
    import torch

    torch.set_num_threads(1)
    z = _features(z)
    d, times = _labels_times(d, times, len(z))
    require(seed in SEEDS, 'Only preregistered initialization seeds 579,580,581 are allowed')
    n, width = z.shape
    generator = torch.Generator(device='cpu')
    generator.manual_seed(int(seed))
    weight = torch.nn.Parameter(torch.randn(width, generator=generator, dtype=torch.float64,
        device='cpu') * .01)
    bias = torch.nn.Parameter(torch.tensor(INITIAL_BIAS, dtype=torch.float64, device='cpu'))
    features = torch.tensor(z, dtype=torch.float64, device='cpu')
    harm = torch.tensor(-d, dtype=torch.float64, device='cpu')
    c = float(times[:, 0].mean())
    saving = torch.tensor((times[:, 0] - times[:, 1]) / c, dtype=torch.float64, device='cpu')
    optimizer = torch.optim.Adam((weight, bias), lr=LEARNING_RATE, betas=(.9, .999),
        eps=1e-8, weight_decay=0., amsgrad=False, foreach=False, fused=False)
    dual = DUAL_INITIAL
    trace = []
    states = {}

    def checkpoint(step):
        current_weight = weight.detach().numpy().copy()
        current_bias = float(bias.detach())
        prediction = predict_gate(z, {'weight': current_weight, 'bias': current_bias,
            'fallback': False, 'threshold': THRESHOLD})
        hard = hard_metrics(prediction['action'], d, times)
        soft = objective(z, current_weight, current_bias, d, times, dual)
        trace.append({
            'step': int(step), 'lambda': float(dual),
            'objective': soft['value'], 'soft_loss': soft['soft_loss'],
            'soft_feasible': soft['soft_feasible'],
            'soft_saving_fraction': soft['soft_saving_fraction'],
            'constraint_violation': soft['constraint_violation'],
            'weight_penalty': soft['weight_penalty'],
            'mean_probability': float(prediction['probability'].mean()),
            **hard,
        })
        if hard['eligible']:
            states[step] = (current_weight.tolist(), current_bias)

    checkpoint(0)
    for step in range(1, STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        probability = torch.sigmoid(features @ weight + bias)
        soft_loss = (probability * harm).mean()
        violation = soft_loss - LOSS_BUDGET
        loss = ROUTER_SECONDS / c - (probability * saving).mean() + dual * violation
        loss = loss + WEIGHT_L2 * weight.square().sum() / 2
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f'Nonfinite objective at step {step}')
        dual_violation = float(violation.detach())
        loss.backward()
        if not bool(torch.isfinite(weight.grad).all()) or not bool(torch.isfinite(bias.grad)):
            raise RuntimeError(f'Nonfinite gradient at step {step}')
        optimizer.step()
        if not bool(torch.isfinite(weight).all()) or not bool(torch.isfinite(bias)):
            raise RuntimeError(f'Nonfinite parameters at step {step}')
        dual = min(DUAL_MAX, max(0., dual + DUAL_RATE * dual_violation))
        if step in CHECKPOINT_STEPS:
            checkpoint(step)

    selected = _select_checkpoint(trace)
    fallback = selected is None
    if fallback:
        selected_weight, selected_bias = np.zeros(width).tolist(), INITIAL_BIAS
        selected_step = None
        selected_metrics = hard_metrics(np.zeros(n, dtype=np.int64), d, times, routing_seconds=0.)
    else:
        selected_weight, selected_bias = states[selected['step']]
        selected_step = selected['step']
        selected_metrics = dict(selected)
    return {
        'kind': 'route5_constrained_gate_v1',
        'policy_kind': 'static_k12_fallback' if fallback else 'linear_sigmoid',
        'seed': int(seed), 'n_fit': int(n), 'feature_count': int(width),
        'weight': selected_weight, 'bias': float(selected_bias),
        'fallback': bool(fallback), 'selected_step': selected_step,
        'threshold': THRESHOLD, 'threshold_rule': 'probability > 0.5 selects K16; tie selects K12',
        'routing_seconds': 0. if fallback else ROUTER_SECONDS,
        'normalizer_C': c, 'trace': trace, 'selected_training_metrics': selected_metrics,
        'optimization_steps': STEPS, 'checkpoint_steps': list(CHECKPOINT_STEPS),
        'learning_rate': LEARNING_RATE, 'weight_l2': WEIGHT_L2, 'loss_budget': LOSS_BUDGET,
        'dual_initial': DUAL_INITIAL, 'dual_rate': DUAL_RATE, 'dual_max': DUAL_MAX,
        'dual_final': float(dual),
        'dual_update': 'pre-Adam probabilities; dual updated after Adam; checkpoint after both',
        'dtype': 'float64', 'device': 'cpu', 'torch_threads': int(torch.get_num_threads()),
    }


def checks():
    """Explicit synthetic checks, with no dataset access or GPU work."""
    import torch

    require(not torch.cuda.is_initialized(), 'Checks require no prior CUDA initialization')
    # Analytic derivatives check the savings/harm sign and unpenalized bias.
    z = np.array([[-1., .5], [.5, -.25], [1., 1.], [0., -.5]])
    d = np.array([-1., 0., 1., -1.])
    times = np.array([[.1, .08], [.2, .23], [.15, .1], [.12, .1]])
    weight, bias, dual = np.array([.2, -.3]), -.4, 1.7
    observed = objective(z, weight, bias, d, times, dual)
    epsilon = 1e-6
    numeric = []
    for index in range(len(weight)):
        positive, negative = weight.copy(), weight.copy()
        positive[index] += epsilon
        negative[index] -= epsilon
        numeric.append((objective(z, positive, bias, d, times, dual)['value']
            - objective(z, negative, bias, d, times, dual)['value']) / (2 * epsilon))
    numeric_bias = (objective(z, weight, bias + epsilon, d, times, dual)['value']
        - objective(z, weight, bias - epsilon, d, times, dual)['value']) / (2 * epsilon)
    gradient_error = float(np.max(np.abs(np.asarray(numeric) - observed['gradient_weight'])))
    assert gradient_error < 1e-8 and abs(numeric_bias - observed['gradient_bias']) < 1e-8
    torch.set_num_threads(1)
    tw = torch.tensor(weight, dtype=torch.float64, requires_grad=True)
    tb = torch.tensor(bias, dtype=torch.float64, requires_grad=True)
    tz = torch.tensor(z, dtype=torch.float64)
    probability = torch.sigmoid(tz @ tw + tb)
    c = times[:, 0].mean()
    saving = torch.tensor((times[:, 0] - times[:, 1]) / c, dtype=torch.float64)
    harm = torch.tensor(-d, dtype=torch.float64)
    torch_loss = ROUTER_SECONDS / c - (probability * saving).mean()
    torch_loss = torch_loss + dual * ((probability * harm).mean() - LOSS_BUDGET)
    torch_loss = torch_loss + WEIGHT_L2 * tw.square().sum() / 2
    torch_loss.backward()
    assert abs(float(torch_loss.detach()) - observed['value']) < 1e-12
    assert np.allclose(tw.grad.numpy(), observed['gradient_weight'], rtol=0, atol=1e-12)
    assert abs(float(tb.grad) - observed['gradient_bias']) < 1e-12

    # Soft feasibility cannot substitute for deployment hard feasibility.
    contrast_z = np.zeros((300, 1))
    contrast_z[:2] = 1
    contrast_d = np.zeros(300)
    contrast_d[:2] = -1
    contrast_times = np.tile([.1, .05], (300, 1))
    contrast_fit = {'weight': [20.], 'bias': -19.96, 'fallback': False}
    contrast_prediction = predict_gate(contrast_z, contrast_fit)
    soft_contrast = objective(contrast_z, [20.], -19.96, contrast_d, contrast_times, 1.)
    hard_contrast = hard_metrics(contrast_prediction['action'], contrast_d, contrast_times)
    assert soft_contrast['soft_feasible'] and not hard_contrast['hard_feasible']
    assert not hard_contrast['eligible']
    tie = predict_gate(np.ones((3, 1)), {'weight': [0.], 'bias': 0., 'fallback': False})
    assert np.array_equal(tie['probability'], np.full(3, .5)) and not tie['action'].any()

    # A measured slowdown must remain a negative saving, never be clipped away.
    negative = hard_metrics([1], [0], [[.1, .15]])
    negative_soft = objective(np.empty((1, 0)), [], 0., [0], [[.1, .15]], 0.)
    assert negative['selected_saving_seconds_before_router'] < 0 and negative['J'] > 1
    assert negative_soft['soft_saving_fraction'] < 0
    no_route = hard_metrics([0, 0], [1, -1], [[.1, .05], [.1, .05]])
    assert np.isclose(no_route['J'], 1 + ROUTER_SECONDS / .1)
    assert np.isclose(no_route['routing_total_seconds'], 2 * ROUTER_SECONDS)
    tied_trace = [{'step': 200, 'J': .8, 'eligible': True},
        {'step': 100, 'J': .8, 'eligible': True}, {'step': 0, 'J': .7, 'eligible': False}]
    assert _select_checkpoint(tied_trace)['step'] == 100

    # A clear separable safe/harmful toy exercises training and hard selection.
    separable_z = np.concatenate((np.ones((100, 1)), -np.ones((100, 1))))
    separable_d = np.concatenate((np.zeros(100), -np.ones(100)))
    separable_times = np.tile([.1, .05], (200, 1))
    separable = fit_gate(separable_z, separable_d, separable_times, 579)
    assert not separable['fallback'], 'Separable safe/harmful synthetic gate found no feasible checkpoint'
    selected = hard_metrics(predict_gate(separable_z, separable)['action'], separable_d, separable_times)
    assert selected['eligible'] and selected['hard_loss'] <= LOSS_BUDGET
    assert separable['optimization_steps'] == 600
    assert [row['step'] for row in separable['trace']] == list(CHECKPOINT_STEPS)
    best = _select_checkpoint(separable['trace'])
    assert separable['selected_step'] == best['step'] and selected['J'] == best['J']
    assert all(0 <= row['lambda'] <= DUAL_MAX for row in separable['trace'])
    repeat = fit_gate(separable_z, separable_d, separable_times, 579)
    assert repeat == separable, 'Same-seed CPU optimization was not reproducible'

    # Identical inputs with conflicting outcomes cannot distinguish the rows.
    # Constant hard actions also cannot meet the required mixed-route coverage.
    nonseparable_z = np.empty((80, 0))
    nonseparable_d = np.tile([-1, 1], 40)
    nonseparable_times = np.tile([.1, .05], (80, 1))
    nonseparable = fit_gate(nonseparable_z, nonseparable_d, nonseparable_times, 580)
    fallback_prediction = predict_gate(nonseparable_z, nonseparable)
    assert nonseparable['fallback'] and nonseparable['selected_step'] is None
    assert not fallback_prediction['action'].any() and not fallback_prediction['probability'].any()
    assert nonseparable['routing_seconds'] == 0
    assert nonseparable['selected_training_metrics']['routing_total_seconds'] == 0
    assert nonseparable['selected_training_metrics']['J'] == 1
    assert all(not row['eligible'] for row in nonseparable['trace'])

    rejected = {}
    for name, args in (
        ('invalid_delta', (np.ones((1, 1)), [1.5], [[.1, .05]], 579)),
        ('invalid_time', (np.ones((1, 1)), [0], [[.1, 0]], 579)),
        ('wrong_row_count', (np.ones((2, 1)), [0], [[.1, .05]], 579)),
        ('nonfinite_feature', (np.array([[np.nan]]), [0], [[.1, .05]], 579)),
        ('unregistered_seed', (np.ones((1, 1)), [0], [[.1, .05]], 1))):
        try:
            fit_gate(*args)
        except ValueError:
            rejected[name] = True
        else:
            raise AssertionError(f'Accepted invalid input: {name}')
    assert not torch.cuda.is_initialized()
    return {
        'passed': True, 'finite_difference_weight_error': gradient_error,
        'finite_difference_bias_error': abs(numeric_bias - observed['gradient_bias']),
        'soft_feasible_hard_infeasible': True, 'exact_tie_selects_k12': True,
        'negative_savings_preserved': True, 'routing_cost_charged_on_all_rows': True,
        'equal_J_selects_earliest_step': True, 'same_seed_exact_reproducibility': True,
        'separable_selected_step': separable['selected_step'],
        'separable_coverage': selected['coverage'], 'separable_J': selected['J'],
        'nonseparable_zero_feature_fallback': True, 'fallback_routing_seconds': 0.,
        'rejected': rejected, 'torch_threads': int(torch.get_num_threads()),
        'cuda_initialized': bool(torch.cuda.is_initialized()),
    }
