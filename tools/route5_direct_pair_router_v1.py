"""Stage38 full-prompt direct K12-to-K16 correctness-difference router.

The three output probabilities are ordered loss, tie, gain, corresponding to
delta = correctness(K16) - correctness(K12) in {-1, 0, +1}. All examples,
including ties, enter the objective. This module does not select data, fit a
deployment threshold, open a held-out partition, or launch work on import.

Representations must be fitted on the training portion of each fold. The
standardization, PCA and whitening match route5_light_router_v1, with an
explicit component count. A trained linear head can be folded into the raw
pooled feature affine map, so deployment does not execute PCA separately.
"""
import os
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'

from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.utils.extmath import randomized_svd

from route5_accuracy_router_v2 import OBSERVATION, sha256
from route5_light_router_v1 import pool_embeddings


STRENGTHS = (.001, .01, .1, 1.)
CLASS_ORDER = ('loss', 'tie', 'gain')
POOLING_SOURCE = Path(__file__).resolve().with_name('route5_light_router_v1.py')


def representation(raw, seed, components=32):
    """Fit exactly the old affine representation, allowing 32 or 128 dimensions."""
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 2 or len(raw) < 2 or raw.shape[1] < 1 or not np.isfinite(raw).all():
        raise ValueError('Representation requires finite [N,D] training features, N >= 2')
    if isinstance(components, bool) or not isinstance(components, (int, np.integer)) or components < 1:
        raise ValueError('PCA component count must be a positive integer')
    mean = raw.mean(0)
    scale = raw.std(0)
    scale = np.where(scale > 1e-6, scale, 1.)
    z = (raw - mean) / scale
    dimension = min(int(components), len(raw) - 1, raw.shape[1])
    _, singular, basis = randomized_svd(z, n_components=dimension,
        n_iter=3, random_state=seed)
    latent_scale = np.maximum(singular / np.sqrt(len(raw)), 1e-4)
    weight = basis / scale[None] / latent_scale[:, None]
    bias = -weight @ mean
    return {'weight': weight, 'bias': bias, 'components': dimension,
        'mean': mean, 'scale': scale, 'latent_scale': latent_scale}


def transform(raw, rep):
    return np.asarray(raw) @ rep['weight'].T + rep['bias']


def fit_direct(z, y_delta, strength):
    """Fit regularized three-class CE; return (weights[d+1,3], fit receipt).

    Intercepts are unpenalized. No class reweighting, subsampling, or removal
    of tied examples is performed, preserving expected-delta units.
    """
    z = np.asarray(z, dtype=np.float64)
    y_delta = np.asarray(y_delta)
    if z.ndim != 2 or len(z) < 1 or z.shape[1] < 1 or not np.isfinite(z).all():
        raise ValueError('Expected finite nonempty [N,D] training design')
    if y_delta.shape != (len(z),) or not np.isin(y_delta, (-1, 0, 1)).all():
        raise ValueError('Targets must be a vector of exact -1/0/+1 differences')
    if not np.isfinite(strength) or strength <= 0:
        raise ValueError('Regularization strength must be finite and positive')
    n, d = z.shape
    design = np.column_stack((z, np.ones(n)))
    labels = (y_delta + 1).astype(np.int64)
    target = np.eye(3)[labels]
    initial = np.zeros((d + 1, 3))
    prior = (target.sum(0) + .5) / (n + 1.5)
    initial[-1] = np.log(prior)

    def objective(flat):
        weights = flat.reshape(d + 1, 3)
        logits = design @ weights
        loss = (logsumexp(logits, axis=-1) - (target * logits).sum(-1)).mean()
        gradient = design.T @ (softmax(logits, axis=-1) - target) / n
        loss += .5 * strength * np.sum(weights[:-1] ** 2)
        gradient[:-1] += strength * weights[:-1]
        return float(loss), gradient.ravel()

    result = minimize(objective, initial.ravel(), jac=True, method='L-BFGS-B',
        options={'maxiter': 300, 'ftol': 1e-10, 'gtol': 1e-6})
    if not np.isfinite(result.x).all() or not result.success:
        raise RuntimeError(f'Direct three-class head did not converge: {result.message}')
    return result.x.reshape(d + 1, 3), {'converged': True,
        'iterations': int(result.nit), 'objective': float(result.fun),
        'message': str(result.message),
        'class_counts': {name: int((labels == i).sum()) for i, name in enumerate(CLASS_ORDER)}}


def head_probabilities(z, weights):
    """Numpy probabilities in loss/tie/gain order for a latent linear head."""
    z, weights = np.asarray(z), np.asarray(weights)
    if z.ndim != 2 or weights.shape != (z.shape[1] + 1, 3):
        raise ValueError('Expected [N,D] features and [D+1,3] head weights')
    return softmax(z @ weights[:-1] + weights[-1], axis=-1)


def expected_delta(probabilities):
    """Return P(gain)-P(loss), supporting NumPy arrays and Torch tensors."""
    if probabilities.shape[-1] != 3:
        raise ValueError('Expected loss/tie/gain probabilities')
    return probabilities[..., 2] - probabilities[..., 0]


class DirectPairRouter(torch.nn.Module):
    """Folded full-token singleton inference, returning three probabilities."""
    def __init__(self, weight, bias):
        super().__init__()
        weight = torch.as_tensor(weight).detach().float().clone()
        bias = torch.as_tensor(bias).detach().float().clone()
        if weight.ndim != 2 or weight.shape[0] != 3 or bias.shape != (3,):
            raise ValueError('Folded router requires weight[3,pooldim] and bias[3]')
        if weight.shape[1] < 4 or (weight.shape[1] - 1) % 3:
            raise ValueError('Folded feature dimension must match mean/std/half-difference/length')
        if not torch.isfinite(weight).all() or not torch.isfinite(bias).all():
            raise ValueError('Folded router weights must be finite')
        self.kind = 'direct_pair'
        self.input_dim = (weight.shape[1] - 1) // 3
        self.register_buffer('weight', weight)
        self.register_buffer('bias', bias)

    def forward(self, embedding):
        if embedding.ndim != 2 or embedding.shape[-1] != self.input_dim:
            raise ValueError('Expected singleton full prompt [T,input_dim]')
        logits = torch.nn.functional.linear(pool_embeddings(embedding), self.weight, self.bias)
        return logits.softmax(-1)

    def delta(self, embedding):
        return expected_delta(self(embedding))


def load_direct(checkpoint, device='cpu'):
    """Load a folded checkpoint and verify the immutable full-token pooling source.

    Required metadata: kind='direct_pair', observation_version=OBSERVATION,
    pooling_source_sha256=sha256(route5_light_router_v1.py), weight and bias.
    The calling driver records training source hashes and selected hyperparameters.
    """
    record = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if record.get('kind') != 'direct_pair' or record.get('observation_version') != OBSERVATION:
        raise ValueError('Wrong direct-pair checkpoint contract')
    if record.get('pooling_source_sha256') != sha256(POOLING_SOURCE):
        raise ValueError('Full-token pooling source differs from checkpoint provenance')
    if 'class_order' in record and tuple(record['class_order']) != CLASS_ORDER:
        raise ValueError('Wrong loss/tie/gain class order')
    router = DirectPairRouter(record['weight'], record['bias'])
    if 'input_dim' in record and record['input_dim'] != router.input_dim:
        raise ValueError('Input embedding dimension differs from folded weights')
    return router.to(device).eval().requires_grad_(False)


def checks():
    """Small CPU-only sign, tie, suffix and affine-fold checks; explicit call only."""
    generator = torch.Generator(device='cpu').manual_seed(380579)
    x = torch.randn(161, 8, generator=generator)
    changed = x.clone()
    changed[150] += 2
    assert not torch.equal(pool_embeddings(x), pool_embeddings(changed)), 'Suffix was ignored'
    assert torch.isfinite(pool_embeddings(torch.ones(1, 8))).all(), 'Singleton pooling is not finite'
    probabilities = np.eye(3)
    assert np.array_equal(expected_delta(probabilities), np.array([-1., 0., 1.]))
    assert torch.equal(expected_delta(torch.eye(3)), torch.tensor([-1., 0., 1.]))

    # A constant design checks that ties retain their full empirical mass.
    delta = np.array([-1] * 12 + [0] * 60 + [1] * 24)
    constant_weights, fit = fit_direct(np.zeros((len(delta), 2)), delta, .1)
    constant = head_probabilities(np.zeros((1, 2)), constant_weights)[0]
    assert fit['class_counts'] == {'loss': 12, 'tie': 60, 'gain': 24}
    assert np.allclose(constant, [12/96, 60/96, 24/96], atol=2e-5)
    assert abs(float(expected_delta(constant)) - float(delta.mean())) < 2e-5

    embeddings = [torch.randn(5 + i % 11, 8, generator=generator) for i in range(48)]
    raw = np.stack([pool_embeddings(embedding).numpy() for embedding in embeddings]).astype(np.float64)
    rep = representation(raw[:36], seed=380579, components=16)
    latent = transform(raw, rep)
    targets = np.tile(np.array([-1, 0, 1]), 12)
    weights, _ = fit_direct(latent[:36], targets, .1)
    folded_weight = weights[:-1].T @ rep['weight']
    folded_bias = weights[-1] + weights[:-1].T @ rep['bias']
    expected = head_probabilities(latent, weights)
    numpy_folded = softmax(raw @ folded_weight.T + folded_bias, axis=-1)
    assert np.allclose(numpy_folded, expected, atol=1e-10)
    model = DirectPairRouter(folded_weight, folded_bias).eval()
    with torch.inference_mode():
        replay = np.stack([model(embedding).numpy() for embedding in embeddings])
    error = float(np.max(np.abs(replay - expected)))
    assert error < 5e-5, f'CPU folded inference mismatch: {error}'
    assert np.allclose(replay.sum(-1), 1., atol=1e-6)
    assert not next(iter(model.buffers())).is_cuda
    return {'passed': True, 'loss_tie_gain_sign': True, 'tie_mass_preserved': True,
        'suffix_after_token128_used': True, 'singleton_finite': True,
        'affine_fold_equivalent': True, 'folded_float32_max_error': error,
        'cpu_only': True}
