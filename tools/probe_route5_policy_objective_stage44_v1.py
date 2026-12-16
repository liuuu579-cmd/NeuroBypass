"""CPU-only comparison of supervised route scoring and full-feedback policy learning.

Stage44 keeps the Stage42 BCE predictor as a baseline and compares it with a
contextual policy trained to maximize observed per-question utility over all
seven routes. Every route's outcome is available for every training example, so
the policy uses the exact expected-return gradient rather than sampled REINFORCE.
This is a training-objective diagnostic on previously consumed research data;
it is not an independent benchmark.
"""
import os
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
              'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_name] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split

from route5_direct_pair_router_v1 import representation, transform
from train_route5_shared_mlp_stage42_v1 import (
    KS, SEED, OVERHEAD, fit_predict, make_model, route_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
FEATURE_RUN = ROOT / 'runs/stage38_direct_pair_20261208_01'
LABEL_RUN = ROOT / 'runs/stage41_fine_20261209_01_labels_main'
LAM = 0.08  # Frozen Stage42 value; no Stage44 tuning on evaluation outcomes.
ENTROPY = 0.001
MAX_EPOCHS = 120
PATIENCE = 14


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def read_jsonl(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def train_policy_model(x_fit, y_fit, saving_fit, x_val, y_val, saving_val, seed):
    """Train exact full-feedback contextual policy; early stop on val utility."""
    torch.manual_seed(seed)
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=.01)
    xf = torch.as_tensor(np.asarray(x_fit, dtype=np.float32))
    yf = torch.as_tensor(np.asarray(y_fit, dtype=np.float32))
    sf = torch.as_tensor(np.asarray(saving_fit, dtype=np.float32))
    xv = torch.as_tensor(np.asarray(x_val, dtype=np.float32))
    yv = torch.as_tensor(np.asarray(y_val, dtype=np.float32))
    sv = torch.as_tensor(np.asarray(saving_val, dtype=np.float32))
    # Center by K12 reward; this leaves every action preference unchanged.
    uf = yf - yf[:, :1] + LAM * sf
    uv = yv - yv[:, :1] + LAM * sv
    generator = torch.Generator(device='cpu').manual_seed(seed + 17)
    best_value, best_epoch, best_state, stale = -math.inf, 0, None, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = torch.randperm(len(xf), generator=generator)
        for start in range(0, len(order), 256):
            idx = order[start:start + 256]
            optimizer.zero_grad(set_to_none=True)
            probs = model(xf[idx]).softmax(-1)
            expected_return = (probs * uf[idx]).sum(-1).mean()
            entropy = -(probs * probs.clamp_min(1e-8).log()).sum(-1).mean()
            loss = -expected_return - ENTROPY * entropy
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite policy objective')
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            probs = model(xv).softmax(-1)
            actions = probs.argmax(-1)
            ix = torch.arange(len(xv))
            value = float((yv[ix, actions] - yv[:, 0] + LAM * sv[ix, actions]).mean())
        if value > best_value + 1e-7:
            best_value, best_epoch, stale = value, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if stale >= PATIENCE:
            break
    if best_state is None:
        raise RuntimeError('No finite policy checkpoint')
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        pred = model(xv).numpy().astype(np.float64)
    return pred, {'best_epoch': best_epoch, 'best_validation_utility': best_value,
                  'epochs_run': epoch}


def fit_predict_policy(x_train, y_train, saving_train, task_train, x_test, seed):
    fit, valid = train_test_split(np.arange(len(y_train)), test_size=.15,
        random_state=seed, stratify=np.asarray(task_train))
    _, receipt = train_policy_model(x_train[fit], y_train[fit], saving_train[fit],
        x_train[valid], y_train[valid], saving_train[valid], seed)
    epochs = receipt['best_epoch']
    torch.manual_seed(seed + 1)
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=.01)
    x = torch.as_tensor(np.asarray(x_train, dtype=np.float32))
    y = torch.as_tensor(np.asarray(y_train, dtype=np.float32))
    saving = torch.as_tensor(np.asarray(saving_train, dtype=np.float32))
    utility = y - y[:, :1] + LAM * saving
    generator = torch.Generator(device='cpu').manual_seed(seed + 31)
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(x), generator=generator)
        for start in range(0, len(order), 256):
            idx = order[start:start + 256]
            optimizer.zero_grad(set_to_none=True)
            probs = model(x[idx]).softmax(-1)
            expected_return = (probs * utility[idx]).sum(-1).mean()
            entropy = -(probs * probs.clamp_min(1e-8).log()).sum(-1).mean()
            loss = -expected_return - ENTROPY * entropy
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.inference_mode():
        pred = model(torch.as_tensor(np.asarray(x_test, dtype=np.float32)))
    receipt['refit_epochs'] = epochs
    return pred.numpy().astype(np.float64), receipt


def actions(scores):
    # A policy's deterministic deployment action is its highest-probability arm.
    return np.asarray(scores).argmax(axis=1)


def metrics(y, cost, choice):
    choice = np.asarray(choice, dtype=int)
    overhead = 0.0 if np.all(choice == 0) else OVERHEAD
    return route_metrics(y, cost, choice, overhead)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True, type=Path)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cpus = sorted(os.sched_getaffinity(0))
    if torch.cuda.is_initialized():
        raise RuntimeError('Stage44 must remain CPU-only')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)

    source_paths = [Path(__file__), ROOT / 'tools/train_route5_shared_mlp_stage42_v1.py',
        ROOT / 'tools/route5_direct_pair_router_v1.py',
        FEATURE_RUN / 'private_pooled_features.npy', FEATURE_RUN / 'feature_receipt.json',
        FEATURE_RUN / 'private_six_pair_pca32_predictions.json',
        LABEL_RUN / 'private_labels.jsonl', LABEL_RUN / 'verification.json',
        LABEL_RUN / 'bank.json']
    hashes = {str(p): digest(p) for p in source_paths}
    feature_receipt = read_json(FEATURE_RUN / 'feature_receipt.json')
    label_receipt = read_json(LABEL_RUN / 'verification.json')
    if not feature_receipt['passed'] or not feature_receipt['all_prompt_tokens_used']:
        raise RuntimeError('Full-prompt feature receipt failed')
    if not label_receipt['passed'] or digest(LABEL_RUN / 'private_labels.jsonl') != label_receipt['labels_sha256']:
        raise RuntimeError('Route label provenance failed')
    features = np.load(FEATURE_RUN / 'private_pooled_features.npy', mmap_mode='r')
    rows = read_jsonl(LABEL_RUN / 'private_labels.jsonl')
    feature_ids = read_json(FEATURE_RUN / 'private_six_pair_pca32_predictions.json')
    ids = feature_ids['train_ids'] + feature_ids['calibration_ids']
    if len(rows) != 7680 or ids != [r['global_id'] for r in rows]:
        raise RuntimeError('Feature-label alignment failed')
    if [r['split'] for r in rows[:6144]] != ['train'] * 6144 or [r['split'] for r in rows[6144:]] != ['calibration'] * 1536:
        raise RuntimeError('Unexpected data partition')
    y = np.asarray([[route['correct'] for route in r['routes']] for r in rows], dtype=np.float32)
    cost = np.asarray([[route['time_seconds'] for route in r['routes']] for r in rows], dtype=np.float64)
    if y.shape != (7680, 7) or cost.shape != y.shape or not np.isfinite(cost).all():
        raise RuntimeError('Unexpected route outcome matrix')
    if [r['k'] for r in read_json(LABEL_RUN / 'bank.json')['routes']] != KS.tolist():
        raise RuntimeError('Route order differs from Stage42')
    task_names = sorted({r['task'] for r in rows})
    task_map = {name: i for i, name in enumerate(task_names)}
    tasks = np.asarray([task_map[r['task']] for r in rows], dtype=np.int64)
    saving = np.broadcast_to((KS - KS[0]) / 28., y.shape).copy().astype(np.float32)

    start = time.time()
    train_idx = np.arange(6144)
    oof_bce = np.zeros((6144, 7), dtype=np.float64)
    oof_policy = np.zeros((6144, 7), dtype=np.float64)
    fold_receipts = []
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    for fold, (fit_idx, valid_idx) in enumerate(folds.split(train_idx, tasks[:6144])):
        rep = representation(features[fit_idx], SEED + fold, components=32)
        x_fit = transform(features[fit_idx], rep).astype(np.float32)
        x_valid = transform(features[valid_idx], rep).astype(np.float32)
        bce_pred, bce_receipt = fit_predict(x_fit, y[fit_idx], tasks[fit_idx], x_valid,
                                            SEED + 100 + fold)
        policy_pred, policy_receipt = fit_predict_policy(x_fit, y[fit_idx], saving[fit_idx],
            tasks[fit_idx], x_valid, SEED + 200 + fold)
        oof_bce[valid_idx] = bce_pred
        oof_policy[valid_idx] = policy_pred
        fold_receipts.append({'fold': fold, 'fit_records': int(len(fit_idx)),
            'evaluation_records': int(len(valid_idx)), 'bce': bce_receipt,
            'direct_policy': policy_receipt})
        print(json.dumps({'event': 'stage44_fold_complete', 'fold': fold,
            'bce_best_epoch': bce_receipt['best_epoch'],
            'policy_best_epoch': policy_receipt['best_epoch']}), flush=True)
        del rep, x_fit, x_valid, bce_pred, policy_pred
        gc.collect()

    oof_rows = {
        'static_K12': metrics(y[:6144], cost[:6144], np.zeros(6144, dtype=int)),
        'BCE_expected_correctness': metrics(y[:6144], cost[:6144], actions(oof_bce + LAM * saving[:6144])),
        'direct_expected_utility_policy': metrics(y[:6144], cost[:6144], actions(oof_policy)),
    }
    # Previously consumed calibration is a development check, not an independent test.
    rep = representation(features[:6144], SEED, components=32)
    x_train = transform(features[:6144], rep).astype(np.float32)
    x_cal = transform(features[6144:], rep).astype(np.float32)
    bce_cal, bce_receipt = fit_predict(x_train, y[:6144], tasks[:6144], x_cal, SEED + 900)
    policy_cal, policy_receipt = fit_predict_policy(x_train, y[:6144], saving[:6144],
        tasks[:6144], x_cal, SEED + 1000)
    cal_rows = {
        'static_K12': metrics(y[6144:], cost[6144:], np.zeros(1536, dtype=int)),
        'BCE_expected_correctness': metrics(y[6144:], cost[6144:], actions(bce_cal + LAM * saving[6144:])),
        'direct_expected_utility_policy': metrics(y[6144:], cost[6144:], actions(policy_cal)),
    }
    summary = {'passed': True, 'stage': 44,
        'question': 'Does direct full-feedback utility optimization improve route selection over BCE correctness prediction?',
        'method': 'Exact expected-return contextual policy objective over all seven observed routes; no sampled REINFORCE.',
        'lambda': LAM, 'entropy_coefficient': ENTROPY,
        'route_k': KS.tolist(), 'oof_training_partition': oof_rows,
        'previously_consumed_development_calibration': cal_rows,
        'fold_receipts': fold_receipts,
        'calibration_fit_receipts': {'bce': bce_receipt, 'direct_policy': policy_receipt},
        'runtime_seconds': time.time() - start, 'cpu_affinity': cpus,
        'source_input_sha256': hashes,
        'scope': 'All 6144 training examples are out-of-fold scored; 1536 calibration examples were previously consumed in Stage42/43 and are not an untouched test set.',
        'limitations': ['A fixed lambda inherited from Stage42 avoids new tuning but may not be optimal for the direct policy.',
            'Stage41 costs are resident likelihood-score proxies; they are not GPU throughput.',
            'This evaluates an offline one-step prompt router, not token-level sequential reinforcement learning.',
            'Calibration results are development evidence only.']}
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    verification = {'passed': True, 'feature_label_alignment': True,
        'fold_local_pca': True, 'full_prompt_features': True,
        'source_inputs_rehashed': all(digest(p) == h for p, h in hashes.items()),
        'cuda_initialized': bool(torch.cuda.is_initialized()), 'cpu_affinity': cpus,
        'per_question_outputs_written': False, 'holdout_read': False}
    (out / 'verification.json').write_text(json.dumps(verification, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'event': 'stage44_complete', 'oof_training_partition': oof_rows,
        'previously_consumed_development_calibration': cal_rows,
        'runtime_seconds': summary['runtime_seconds']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
