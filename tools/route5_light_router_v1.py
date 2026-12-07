"""Train-only regularized full-prompt routers; no holdout access.

Pairwise targets use all examples and three classes (-1,0,+1). For i<j,
delta is y[j]-y[i]. Expected deltas are projected to centered route scores;
scores[j]-scores[i] has the same units as correctness probability differences.
"""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import argparse
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.extmath import randomized_svd
from route5_accuracy_router_v2 import (OBSERVATION, load_features, read_rows,
    row_targets, save_json, sha256)

PAIRS = tuple(combinations(range(4), 2))
STRENGTHS = (.001, .01, .1, 1.)
ARMS = ('light_bce', 'light_pairwise')


def pool_embeddings(embedding):
    if embedding.ndim != 2 or len(embedding) < 1:
        raise ValueError('Expected one nonempty full prompt [T,D]')
    x = embedding.float()
    var, mean = torch.var_mean(x, dim=0, unbiased=False)
    n = len(x)
    difference = x[n//2:].mean(0)-x[:n//2].mean(0) if n > 1 else torch.zeros_like(mean)
    return torch.cat((mean, var.clamp_min(0).sqrt(), difference,
        x.new_tensor([np.log1p(n)])))


def relative_scores(delta):
    # Least-squares projection of complete-graph differences; sum(scores)=0.
    output = np.zeros((len(delta), 4), dtype=float)
    for index, (i, j) in enumerate(PAIRS):
        output[:, i] -= delta[:, index]/4
        output[:, j] += delta[:, index]/4
    return output


def relative_mse(y, scores):
    return float(np.mean(np.stack([(scores[:, j]-scores[:, i])-(y[:, j]-y[:, i])
        for i, j in PAIRS], axis=1)**2))


class LightRouter(torch.nn.Module):
    def __init__(self, kind, weight, bias):
        super().__init__()
        self.kind = kind
        self.register_buffer('weight', weight.float())
        self.register_buffer('bias', bias.float())
        transform = torch.zeros(6, 4)
        for index, (i, j) in enumerate(PAIRS):
            transform[index, i] = -.25; transform[index, j] = .25
        self.register_buffer('pair_transform', transform)

    def forward(self, embedding):
        value = torch.nn.functional.linear(pool_embeddings(embedding), self.weight, self.bias)
        if self.kind == 'light_bce':
            return value.sigmoid()
        probability = value.reshape(6, 3).softmax(-1)
        return (probability[:, 2]-probability[:, 0]) @ self.pair_transform


def load_router(checkpoint, device='cpu'):
    row = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if row['observation_version'] != OBSERVATION or row['kind'] not in ARMS:
        raise ValueError('Wrong light checkpoint contract')
    return LightRouter(row['kind'], row['weight'], row['bias']).to(device).eval().requires_grad_(False)


@torch.inference_mode()
def predict_scores(router, embeddings, device='cpu', batch=1):
    if batch != 1:
        raise ValueError('Pilot uses exact singleton replay')
    return np.asarray([router(x.to(device)).cpu().numpy() for x in embeddings], dtype=np.float64)


def representation(raw, seed):
    mean = raw.mean(0); scale = raw.std(0)
    scale = np.where(scale > 1e-6, scale, 1.)
    z = (raw-mean)/scale
    dimension = min(32, len(raw)-1, raw.shape[1])
    _, singular, components = randomized_svd(z, n_components=dimension,
        n_iter=3, random_state=seed)
    latent_scale = np.maximum(singular/np.sqrt(len(raw)), 1e-4)
    # The affine map includes both feature standardization and latent whitening.
    weight = components/scale[None]/latent_scale[:, None]
    bias = -weight@mean
    return {'weight': weight, 'bias': bias, 'components': dimension,
        'mean': mean, 'scale': scale, 'latent_scale': latent_scale}


def transform(raw, rep):
    return raw@rep['weight'].T+rep['bias']


def fit_head(z, y, kind, strength):
    n, d = z.shape
    design = np.column_stack((z, np.ones(n)))
    if kind == 'light_bce':
        target = y
        initial = np.zeros((d+1, 4))
        prior = y.mean(0).clip(1e-4, 1-1e-4)
        initial[-1] = np.log(prior/(1-prior))
        def objective(flat):
            weights = flat.reshape(d+1, 4)
            logits = design@weights
            loss = (np.logaddexp(0, logits)-target*logits).mean()
            gradient = design.T@(expit(logits)-target)/(n*4)
            loss += .5*strength*np.sum(weights[:-1]**2)
            gradient[:-1] += strength*weights[:-1]
            return float(loss), gradient.ravel()
    else:
        labels = np.stack([y[:, j]-y[:, i]+1 for i, j in PAIRS], axis=1).astype(int)
        target = np.eye(3)[labels]
        initial = np.zeros((d+1, 18))
        prior = (target.sum(0)+.5)/(n+1.5)
        initial[-1] = np.log(prior).reshape(-1)
        def objective(flat):
            weights = flat.reshape(d+1, 18)
            logits = (design@weights).reshape(n, 6, 3)
            loss = (logsumexp(logits, -1)-(target*logits).sum(-1)).mean()
            gradient = design.T@(softmax(logits, -1)-target).reshape(n, 18)/(n*6)
            loss += .5*strength*np.sum(weights[:-1]**2)
            gradient[:-1] += strength*weights[:-1]
            return float(loss), gradient.ravel()
    result = minimize(objective, initial.ravel(), jac=True, method='L-BFGS-B',
        options={'maxiter': 300, 'ftol': 1e-10, 'gtol': 1e-6})
    if not np.isfinite(result.x).all() or not result.success:
        raise RuntimeError(f'Linear head fit did not converge: {result.message}')
    shape = (d+1, 4 if kind == 'light_bce' else 18)
    return result.x.reshape(shape), {'converged': True, 'iterations': int(result.nit),
        'objective': float(result.fun), 'message': str(result.message)}


def head_scores(z, weights, kind):
    logits = z@weights[:-1]+weights[-1]
    if kind == 'light_bce':
        return expit(logits)
    probabilities = softmax(logits.reshape(len(z), 6, 3), -1)
    return relative_scores(probabilities[:, :, 2]-probabilities[:, :, 0])


def pooled_features(rows, allowed):
    # Shards have independently audited IDs. Release full-token features once pooled.
    features = load_features(rows, allowed)
    with torch.inference_mode():
        result = np.stack([pool_embeddings(x).numpy() for x in features]).astype(np.float64)
    return result


def cpu_setup():
    available = sorted(os.sched_getaffinity(0))
    ids = available[:min(10, len(available))]
    os.sched_setaffinity(0, ids)
    torch.set_num_threads(min(4, len(ids))); torch.set_num_interop_threads(1)
    return ids


def checks():
    torch.manual_seed(34)
    x = torch.randn(160, 8)
    changed = x.clone(); changed[150] += 2
    if torch.equal(pool_embeddings(x), pool_embeddings(changed)):
        raise AssertionError('Suffix ignored')
    require = torch.isfinite(pool_embeddings(torch.ones(1, 8))).all()
    assert require
    truth = np.asarray([[0., 1., 0., 1.], [1., 0., 0., 0.]])
    delta = np.stack([truth[:, j]-truth[:, i] for i, j in PAIRS], 1)
    assert np.allclose(relative_scores(delta), truth-truth.mean(1, keepdims=True))
    raw = np.random.default_rng(34).normal(size=(48, 25))
    rep = representation(raw[:36], 34)
    z = transform(raw, rep)
    for kind in ARMS:
        targets = np.random.default_rng(35).integers(0, 2, size=(36, 4)).astype(float)
        weights, _ = fit_head(z[:36], targets, kind, .1)
        weight = weights[:-1].T@rep['weight']
        bias = weights[-1]+weights[:-1].T@rep['bias']
        flat = raw@weight.T+bias
        expected = head_scores(z, weights, kind)
        actual = expit(flat) if kind == 'light_bce' else relative_scores(
            softmax(flat.reshape(len(raw), 6, 3), -1)[:, :, 2]-softmax(flat.reshape(len(raw), 6, 3), -1)[:, :, 0])
        assert np.allclose(actual, expected, atol=1e-10)
    return {'passed': True, 'all_suffix_tokens_used': True, 'one_token_finite': True,
        'pairwise_sign_and_centering': True, 'folded_affine_equivalent': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-file', type=Path)
    parser.add_argument('--calibration-file', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    cpus = cpu_setup()
    if args.self_check:
        print(json.dumps(checks())); return
    assert args.train_file and args.calibration_file and args.out
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=False)
    train = read_rows(args.train_file); cal = read_rows(args.calibration_file)
    assert all(r['split'] == 'train' for r in train)
    assert all(r['split'] == 'calibration' for r in cal)
    assert not {r['global_id'] for r in train}&{r['global_id'] for r in cal}
    input_hashes = {str(p): sha256(p) for p in (args.train_file, args.calibration_file)}
    shards = sorted({r['feature_shard'] for r in train+cal})
    feature_hashes = {p: sha256(p) for p in shards}
    source_hash = sha256(__file__)
    save_json(out/'protocol.json', {'source_sha256': source_hash, 'inputs_sha256': input_hashes,
        'feature_shards_sha256': feature_hashes, 'cpus': cpus, 'torch_threads': torch.get_num_threads(),
        'arms': list(ARMS), 'strengths': list(STRENGTHS), 'cv_folds': 3, 'seed': 579,
        'components': 32, 'observation_version': OBSERVATION, 'holdout_access': False,
        'selection': 'Train3fold relative-correctness MSE; fold-local standardization/PCA; strongest regularization on exact tie',
        'pooling': 'All token mean, standard deviation, second-half minus first-half means, log1p length',
        'created_unix': time.time()})
    print(json.dumps({'event': 'light_pooling', 'train': len(train), 'calibration': len(cal)}), flush=True)
    raw = pooled_features(train, {'train'}); rawcal = pooled_features(cal, {'calibration'})
    y = row_targets(train); yc = row_targets(cal)
    stratify = np.asarray([r['task'] for r in train])
    cv = {kind: {strength: [] for strength in STRENGTHS} for kind in ARMS}
    for fold, (fit, valid) in enumerate(StratifiedKFold(3, shuffle=True, random_state=579).split(raw, stratify)):
        rep = representation(raw[fit], 579+fold)
        zfit, zvalid = transform(raw[fit], rep), transform(raw[valid], rep)
        for kind in ARMS:
            for strength in STRENGTHS:
                weights, status = fit_head(zfit, y[fit], kind, strength)
                error = relative_mse(y[valid], head_scores(zvalid, weights, kind))
                cv[kind][strength].append(error)
                print(json.dumps({'event': 'light_cv', 'fold': fold, 'arm': kind,
                    'strength': strength, 'relative_mse': error, **status}), flush=True)
    rep = representation(raw, 579); z = transform(raw, rep); zcal = transform(rawcal, rep)
    results = []
    for kind in ARMS:
        strength = min(STRENGTHS, key=lambda s: (float(np.mean(cv[kind][s])), -s))
        weights, status = fit_head(z, y, kind, strength)
        weight = weights[:-1].T@rep['weight']
        bias = weights[-1]+weights[:-1].T@rep['bias']
        path = out/f'private_{kind}.pth'
        with path.open('xb') as stream:
            torch.save({'kind': kind, 'weight': torch.tensor(weight, dtype=torch.float32),
                'bias': torch.tensor(bias, dtype=torch.float32), 'observation_version': OBSERVATION,
                'input_dim': (raw.shape[1]-1)//3, 'strength': strength, 'source_sha256': source_hash,
                'selection': 'Train-only3fold relative MSE', 'train_label_sha256': input_hashes[str(args.train_file)]}, stream)
        ptr, pcal = head_scores(z, weights, kind), head_scores(zcal, weights, kind)
        # CPUFP32 folded logits replay; GPU singleton predictions recalculated by pilot before freeze.
        model = load_router(path)
        with torch.inference_mode():
            folded = torch.nn.functional.linear(torch.tensor(rawcal, dtype=torch.float32), model.weight, model.bias)
            if kind == 'light_bce':
                replay = folded.sigmoid().numpy()
            else:
                p = folded.reshape(len(rawcal), 6, 3).softmax(-1)
                replay = ((p[:, :, 2]-p[:, :, 0])@model.pair_transform).numpy()
        max_error = float(np.max(np.abs(pcal-replay)))
        if max_error > 5e-4:
            raise ValueError(f'Folded FP32 inference drift: {max_error}')
        save_json(out/f'private_{kind}_predictions.json', {'train_ids': [r['global_id'] for r in train],
            'calibration_ids': [r['global_id'] for r in cal], 'train_scores': ptr.tolist(),
            'calibration_scores': pcal.tolist()})
        entry = {'arm': kind, 'checkpoint': str(path), 'checkpoint_sha256': sha256(path),
            'strength': strength, 'cv_scores': {str(k): v for k, v in cv[kind].items()},
            'train_relative_mse': relative_mse(y, ptr), 'calibration_relative_mse': relative_mse(yc, pcal),
            'folded_float32_max_error': max_error, 'fit': status}
        results.append(entry)
        print(json.dumps({'event': 'light_arm_complete', **{k: v for k, v in entry.items() if k not in ('cv_scores', 'fit')}}), flush=True)
    for path, digest in {**input_hashes, **feature_hashes}.items():
        assert sha256(path) == digest, path
    assert sha256(__file__) == source_hash
    save_json(out/'training_summary.json', {'passed': True, 'arms': results,
        'train_records': len(train), 'calibration_records': len(cal), 'holdout_access': False,
        'cpu_ids': cpus, 'completed_unix': time.time()})


if __name__ == '__main__':
    main()
