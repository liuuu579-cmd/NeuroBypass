"""Stage45: sampled-action REINFORCE against full-feedback route outcomes.

This is an offline simulation: each training prompt has observed outcomes for
all seven actions, but each REINFORCE update samples one action and uses only
that sampled action's reward. A learned state-value baseline reduces variance.
Five random seeds quantify optimization variance. The three-fold OOF evaluation
reuses the already-consumed Stage41 research data and is not a new benchmark.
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
    KS, SEED, OVERHEAD, fit_predict, route_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
FEATURE_RUN = ROOT / 'runs/stage38_direct_pair_20261208_01'
LABEL_RUN = ROOT / 'runs/stage41_fine_20261209_01_labels_main'
STAGE44_SUMMARY = ROOT / 'runs/stage44_policy_objective_20261216_02/artifacts/summary.json'
LAM = 0.08
ENTROPY_COEF = 0.001
CRITIC_COEF = 0.5
GRAD_CLIP = 1.0
MAX_EPOCHS = 120
PATIENCE = 14
SEEDS = (451, 452, 453, 454, 455)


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


def make_actor_critic():
    class ActorCritic(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = torch.nn.Sequential(
                torch.nn.Linear(32, 64), torch.nn.GELU(), torch.nn.Dropout(.20),
                torch.nn.Linear(64, 32), torch.nn.GELU(), torch.nn.Dropout(.10))
            self.actor = torch.nn.Linear(32, 7)
            self.critic = torch.nn.Linear(32, 1)

        def forward(self, x):
            h = self.trunk(x)
            return self.actor(h), self.critic(h).squeeze(-1)

    return ActorCritic()


def utility_matrix(y, saving):
    # Relative rewards make K12 exactly zero and avoid rewarding baseline accuracy.
    return np.asarray(y, dtype=np.float32) - np.asarray(y[:, :1], dtype=np.float32) \
        + LAM * np.asarray(saving, dtype=np.float32)


def train_sampled_actor(x_fit, utility_fit, x_val, utility_val, seed):
    torch.manual_seed(seed)
    model = make_actor_critic()
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=.01)
    xf = torch.as_tensor(np.asarray(x_fit, dtype=np.float32))
    uf = torch.as_tensor(np.asarray(utility_fit, dtype=np.float32))
    xv = torch.as_tensor(np.asarray(x_val, dtype=np.float32))
    uv = torch.as_tensor(np.asarray(utility_val, dtype=np.float32))
    order_generator = torch.Generator(device='cpu').manual_seed(seed + 17)
    sampled_actions = np.zeros(7, dtype=np.int64)
    best_return, best_epoch, best_state, stale = -math.inf, 0, None, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = torch.randperm(len(xf), generator=order_generator)
        for start in range(0, len(order), 256):
            idx = order[start:start + 256]
            optimizer.zero_grad(set_to_none=True)
            logits, value = model(xf[idx])
            distribution = torch.distributions.Categorical(logits=logits)
            action = distribution.sample()
            reward = uf[idx].gather(1, action[:, None]).squeeze(1)
            advantage = reward - value.detach()
            actor_loss = -(distribution.log_prob(action) * advantage).mean()
            critic_loss = 0.5 * (value - reward).square().mean()
            entropy = distribution.entropy().mean()
            loss = actor_loss + CRITIC_COEF * critic_loss - ENTROPY_COEF * entropy
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite REINFORCE loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            sampled_actions += np.bincount(action.detach().numpy(), minlength=7)

        model.eval()
        with torch.inference_mode():
            logits, _ = model(xv)
            action = logits.argmax(-1)
            row = torch.arange(len(xv))
            greedy_return = float(uv[row, action].mean())
        if greedy_return > best_return + 1e-8:
            best_return, best_epoch, stale = greedy_return, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if stale >= PATIENCE:
            break
    if best_state is None:
        raise RuntimeError('REINFORCE did not produce a finite checkpoint')
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        logits, _ = model(xv)
        probabilities = logits.softmax(-1).numpy().astype(np.float64)
    receipt = {'best_epoch': best_epoch, 'best_validation_greedy_return': best_return,
        'epochs_run': epoch, 'sampled_action_counts': sampled_actions.tolist(),
        'sampled_action_entropy_nats': float(-np.sum(
            (sampled_actions / max(1, sampled_actions.sum())) *
            np.log(np.maximum(sampled_actions / max(1, sampled_actions.sum()), 1e-12))))}
    return probabilities, receipt


def fit_predict_sampled(x_train, y_train, saving_train, task_train, x_test, seed):
    utility = utility_matrix(y_train, saving_train)
    fit, valid = train_test_split(np.arange(len(y_train)), test_size=.15,
        random_state=seed, stratify=np.asarray(task_train))
    _, receipt = train_sampled_actor(x_train[fit], utility[fit], x_train[valid],
                                     utility[valid], seed)
    epochs = receipt['best_epoch']
    torch.manual_seed(seed + 1)
    model = make_actor_critic()
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=.01)
    x = torch.as_tensor(np.asarray(x_train, dtype=np.float32))
    u = torch.as_tensor(np.asarray(utility, dtype=np.float32))
    order_generator = torch.Generator(device='cpu').manual_seed(seed + 31)
    sampled_actions = np.zeros(7, dtype=np.int64)
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(x), generator=order_generator)
        for start in range(0, len(order), 256):
            idx = order[start:start + 256]
            optimizer.zero_grad(set_to_none=True)
            logits, value = model(x[idx])
            distribution = torch.distributions.Categorical(logits=logits)
            action = distribution.sample()
            reward = u[idx].gather(1, action[:, None]).squeeze(1)
            actor_loss = -(distribution.log_prob(action) * (reward - value.detach())).mean()
            critic_loss = 0.5 * (value - reward).square().mean()
            loss = actor_loss + CRITIC_COEF * critic_loss - ENTROPY_COEF * distribution.entropy().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            sampled_actions += np.bincount(action.detach().numpy(), minlength=7)
    model.eval()
    with torch.inference_mode():
        logits, _ = model(torch.as_tensor(np.asarray(x_test, dtype=np.float32)))
        probabilities = logits.softmax(-1).numpy().astype(np.float64)
    receipt['refit_epochs'] = epochs
    receipt['refit_sampled_action_counts'] = sampled_actions.tolist()
    return probabilities, receipt


def route_metrics_for_choice(y, cost, choice):
    choice = np.asarray(choice, dtype=np.int64)
    overhead = 0.0 if np.all(choice == 0) else OVERHEAD
    return route_metrics(y, cost, choice, overhead)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cpus = sorted(os.sched_getaffinity(0))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_initialized():
        raise RuntimeError('Stage45 is CPU-only')

    source_paths = [Path(__file__), ROOT / 'tools/train_route5_shared_mlp_stage42_v1.py',
        ROOT / 'tools/route5_direct_pair_router_v1.py',
        ROOT / 'tools/probe_route5_policy_objective_stage44_v1.py',
        FEATURE_RUN / 'private_pooled_features.npy', FEATURE_RUN / 'feature_receipt.json',
        FEATURE_RUN / 'private_six_pair_pca32_predictions.json',
        LABEL_RUN / 'private_labels.jsonl', LABEL_RUN / 'verification.json',
        LABEL_RUN / 'bank.json', STAGE44_SUMMARY]
    hashes = {str(path): digest(path) for path in source_paths}
    feature_receipt = read_json(FEATURE_RUN / 'feature_receipt.json')
    label_receipt = read_json(LABEL_RUN / 'verification.json')
    if not feature_receipt['passed'] or not feature_receipt['all_prompt_tokens_used']:
        raise RuntimeError('Full-prompt feature receipt failed')
    if not label_receipt['passed'] or digest(LABEL_RUN / 'private_labels.jsonl') != label_receipt['labels_sha256']:
        raise RuntimeError('Stage41 route labels failed provenance checks')
    features = np.load(FEATURE_RUN / 'private_pooled_features.npy', mmap_mode='r')
    rows = read_jsonl(LABEL_RUN / 'private_labels.jsonl')
    ids = read_json(FEATURE_RUN / 'private_six_pair_pca32_predictions.json')
    ordered_ids = ids['train_ids'] + ids['calibration_ids']
    if len(rows) != 7680 or ordered_ids != [row['global_id'] for row in rows]:
        raise RuntimeError('Feature and label ids are misaligned')
    if [row['split'] for row in rows[:6144]] != ['train'] * 6144 or \
       [row['split'] for row in rows[6144:]] != ['calibration'] * 1536:
        raise RuntimeError('Unexpected train/calibration partition')
    y = np.asarray([[route['correct'] for route in row['routes']] for row in rows], dtype=np.float32)
    cost = np.asarray([[route['time_seconds'] for route in row['routes']] for row in rows], dtype=np.float64)
    if y.shape != (7680, 7) or cost.shape != y.shape or not np.isfinite(cost).all():
        raise RuntimeError('Unexpected route outcome matrix')
    if [row['k'] for row in read_json(LABEL_RUN / 'bank.json')['routes']] != KS.tolist():
        raise RuntimeError('Route action order mismatch')
    task_names = sorted({row['task'] for row in rows})
    task_map = {name: index for index, name in enumerate(task_names)}
    tasks = np.asarray([task_map[row['task']] for row in rows], dtype=np.int64)
    saving = np.broadcast_to((KS - KS[0]) / 28., y.shape).copy().astype(np.float32)

    start = time.time()
    train_idx = np.arange(6144)
    oof_bce = np.zeros((6144, 7), dtype=np.float64)
    oof_reinforce = np.zeros((len(SEEDS), 6144, 7), dtype=np.float64)
    fold_receipts = []
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    for fold, (fit_idx, eval_idx) in enumerate(folds.split(train_idx, tasks[:6144])):
        rep = representation(features[fit_idx], SEED + fold, components=32)
        x_fit = transform(features[fit_idx], rep).astype(np.float32)
        x_eval = transform(features[eval_idx], rep).astype(np.float32)
        bce_pred, bce_receipt = fit_predict(x_fit, y[fit_idx], tasks[fit_idx], x_eval,
                                            SEED + 100 + fold)
        oof_bce[eval_idx] = bce_pred
        seed_receipts = []
        for seed_index, base_seed in enumerate(SEEDS):
            seed = base_seed + fold * 1000
            probabilities, receipt = fit_predict_sampled(x_fit, y[fit_idx], saving[fit_idx],
                tasks[fit_idx], x_eval, seed)
            oof_reinforce[seed_index, eval_idx] = probabilities
            seed_receipts.append({'seed': seed, **receipt})
            print(json.dumps({'event': 'stage45_seed_fold_complete', 'fold': fold,
                'seed': seed, 'best_epoch': receipt['best_epoch'],
                'sampled_action_entropy_nats': receipt['sampled_action_entropy_nats']}), flush=True)
        fold_receipts.append({'fold': fold, 'fit_records': int(len(fit_idx)),
            'evaluation_records': int(len(eval_idx)), 'bce': bce_receipt,
            'reinforce_seeds': seed_receipts})
        del rep, x_fit, x_eval, bce_pred
        gc.collect()

    k12_choice = np.zeros(6144, dtype=np.int64)
    baseline = route_metrics_for_choice(y[:6144], cost[:6144], k12_choice)
    bce_choice = np.argmax(oof_bce + LAM * saving[:6144], axis=1)
    bce_metrics = route_metrics_for_choice(y[:6144], cost[:6144], bce_choice)
    reinforce_metrics = []
    for seed_index, seed in enumerate(SEEDS):
        choice = oof_reinforce[seed_index].argmax(1)
        reinforce_metrics.append({'seed': seed,
            **route_metrics_for_choice(y[:6144], cost[:6144], choice)})
    numeric_fields = ['accuracy', 'delta_pp_vs_k12', 'mean_k', 'proxy_saving_fraction']
    reinforce_mean_std = {field: {
        'mean': float(np.mean([row[field] for row in reinforce_metrics])),
        'std': float(np.std([row[field] for row in reinforce_metrics], ddof=1))}
        for field in numeric_fields}
    historical_stage44 = read_json(STAGE44_SUMMARY)['oof_training_partition']
    summary = {'passed': True, 'stage': 45,
        'question': 'Does sampled-action REINFORCE improve prompt-conditioned route selection?',
        'method': 'Categorical action sampling plus sampled reward only, state-value critic baseline, entropy bonus, and greedy deployment.',
        'training_reward': 'correct(route)-correct(K12)+0.08*(K-12)/28',
        'seed_count': len(SEEDS), 'seeds': list(SEEDS), 'route_k': KS.tolist(),
        'oof': {'static_K12': baseline, 'Stage42_BCE': bce_metrics,
            'Stage44_exact_expected_utility': historical_stage44['direct_expected_utility_policy'],
            'REINFORCE_per_seed': reinforce_metrics,
            'REINFORCE_mean_and_seed_std': reinforce_mean_std},
        'fold_receipts': fold_receipts,
        'runtime_seconds': time.time() - start, 'cpu_affinity': cpus,
        'source_input_sha256': hashes,
        'scope': 'Three-fold OOF on 6144 Stage41 training examples, five random seeds. The 1536-question calibration set and all historical holdouts were not read for model selection or scored in this stage.',
        'limitations': ['All-action outcomes are stored, but each REINFORCE gradient uses only one sampled action outcome; this simulates exploration without collecting new online data.',
            'Greedy deployment is evaluated; stochastic inference is not proposed.',
            'Stage41 costs and Stage42 assumed 0.9 ms router overhead are proxies, not new GPU throughput.',
            'OOF results are training-source diagnostics and do not establish generalization to new tasks.']}
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    verification = {'passed': True, 'feature_label_alignment': True,
        'fold_local_pca': True, 'all_prompt_tokens_used': True,
        'sampled_action_only_reward_gather': True,
        'training_seeds': list(SEEDS), 'source_input_hashes_unchanged': all(
            digest(path) == value for path, value in hashes.items()),
        'cuda_initialized': bool(torch.cuda.is_initialized()), 'cpu_affinity': cpus,
        'per_question_predictions_written': False, 'calibration_or_holdout_read': False}
    (out / 'verification.json').write_text(json.dumps(verification, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'event': 'stage45_complete', 'oof': summary['oof'],
        'runtime_seconds': summary['runtime_seconds']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
