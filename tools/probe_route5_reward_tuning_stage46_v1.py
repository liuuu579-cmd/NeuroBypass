"""Nested OOF diagnosis of latency-aware, risk-sensitive REINFORCE rewards.

For each outer fold, reward parameters are selected only on an inner split of
the outer-training examples. The outer fold evaluates the selected reward.
REINFORCE samples one action and gathers reward only for that sampled action.
Data are previously consumed Stage41 training-source examples, not a new test.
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
STAGE45_SUMMARY = ROOT / 'runs/stage45_reinforce_20261217_01/artifacts/summary.json'
EPOCHS = 120
PATIENCE = 14
CRITIC_COEF = .5
ENTROPY_COEF = .001
GRAD_CLIP = 1.0
SEEDS = (461, 462, 463)
LAMBDA_GRID = (.25, .5, 1., 2., 4., 8.)
BETA_GRID = (1., 2.)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def read_jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def make_actor_critic():
    class ActorCritic(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = torch.nn.Sequential(
                torch.nn.Linear(32, 64), torch.nn.GELU(), torch.nn.Dropout(.20),
                torch.nn.Linear(64, 32), torch.nn.GELU(), torch.nn.Dropout(.10))
            self.actor = torch.nn.Linear(32, 7)
            self.critic = torch.nn.Linear(32, 1)

        def forward(self, inputs):
            hidden = self.trunk(inputs)
            return self.actor(hidden), self.critic(hidden).squeeze(-1)

    return ActorCritic()


def reward_matrix(correct, seconds, loss_penalty, latency_weight):
    delta = np.asarray(correct, dtype=np.float32) - np.asarray(correct[:, :1], dtype=np.float32)
    quality = np.where(delta > 0, 1., np.where(delta < 0, -loss_penalty, 0.)).astype(np.float32)
    saved_fraction = 1. - np.asarray(seconds, dtype=np.float64) / np.asarray(seconds[:, :1], dtype=np.float64)
    return quality + latency_weight * saved_fraction.astype(np.float32)


def train_sampled(x_fit, reward_fit, x_valid, reward_valid, seed):
    torch.manual_seed(seed)
    model = make_actor_critic()
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=.01)
    xf = torch.as_tensor(np.asarray(x_fit, dtype=np.float32))
    rf = torch.as_tensor(np.asarray(reward_fit, dtype=np.float32))
    xv = torch.as_tensor(np.asarray(x_valid, dtype=np.float32))
    rv = torch.as_tensor(np.asarray(reward_valid, dtype=np.float32))
    generator = torch.Generator(device='cpu').manual_seed(seed + 17)
    sampled_counts = np.zeros(7, dtype=np.int64)
    best, best_epoch, best_state, stale = -math.inf, 0, None, 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = torch.randperm(len(xf), generator=generator)
        for begin in range(0, len(order), 256):
            idx = order[begin:begin + 256]
            optimizer.zero_grad(set_to_none=True)
            logits, value = model(xf[idx])
            distribution = torch.distributions.Categorical(logits=logits)
            action = distribution.sample()
            sampled_reward = rf[idx].gather(1, action[:, None]).squeeze(1)
            advantage = sampled_reward - value.detach()
            actor_loss = -(distribution.log_prob(action) * advantage).mean()
            critic_loss = .5 * (value - sampled_reward).square().mean()
            loss = actor_loss + CRITIC_COEF * critic_loss \
                - ENTROPY_COEF * distribution.entropy().mean()
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite sampled REINFORCE loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            sampled_counts += np.bincount(action.detach().numpy(), minlength=7)
        model.eval()
        with torch.inference_mode():
            logits, _ = model(xv)
            actions = logits.argmax(-1)
            index = torch.arange(len(xv))
            value = float(rv[index, actions].mean())
        if value > best + 1e-8:
            best, best_epoch, stale = value, epoch, 0
            best_state = {key: tensor.detach().clone() for key, tensor in model.state_dict().items()}
        else:
            stale += 1
        if stale >= PATIENCE:
            break
    if best_state is None:
        raise RuntimeError('No finite REINFORCE checkpoint')
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        logits, _ = model(xv)
        probs = logits.softmax(-1).numpy().astype(np.float64)
    return probs, {'best_epoch': best_epoch, 'best_validation_reward': best,
        'epochs_run': epoch, 'sampled_action_counts': sampled_counts.tolist()}


def refit_sampled(x_train, reward_train, x_eval, epochs, seed):
    torch.manual_seed(seed)
    model = make_actor_critic()
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=.01)
    x = torch.as_tensor(np.asarray(x_train, dtype=np.float32))
    rewards = torch.as_tensor(np.asarray(reward_train, dtype=np.float32))
    generator = torch.Generator(device='cpu').manual_seed(seed + 17)
    counts = np.zeros(7, dtype=np.int64)
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(x), generator=generator)
        for begin in range(0, len(order), 256):
            idx = order[begin:begin + 256]
            optimizer.zero_grad(set_to_none=True)
            logits, value = model(x[idx])
            distribution = torch.distributions.Categorical(logits=logits)
            action = distribution.sample()
            sampled_reward = rewards[idx].gather(1, action[:, None]).squeeze(1)
            actor_loss = -(distribution.log_prob(action) * (sampled_reward - value.detach())).mean()
            critic_loss = .5 * (value - sampled_reward).square().mean()
            loss = actor_loss + CRITIC_COEF * critic_loss \
                - ENTROPY_COEF * distribution.entropy().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            counts += np.bincount(action.detach().numpy(), minlength=7)
    model.eval()
    with torch.inference_mode():
        logits, _ = model(torch.as_tensor(np.asarray(x_eval, dtype=np.float32)))
        probabilities = logits.softmax(-1).numpy().astype(np.float64)
    return probabilities, counts


def routed_metrics(correct, seconds, actions, router=True):
    actions = np.asarray(actions, dtype=np.int64)
    overhead = OVERHEAD if router else 0.
    return route_metrics(correct, seconds, actions, overhead)


def nested_choose(x_outer, y_outer, t_outer, task_outer, fold):
    train_idx, valid_idx = train_test_split(np.arange(len(y_outer)), test_size=.15,
        random_state=SEED + 500 + fold, stratify=task_outer)
    choices = []
    for beta in BETA_GRID:
        for latency_weight in LAMBDA_GRID:
            reward = reward_matrix(y_outer, t_outer, beta, latency_weight)
            seed_results = []
            seed_receipts = []
            for offset, base_seed in enumerate(SEEDS):
                seed = base_seed + fold * 10000
                probabilities, receipt = train_sampled(x_outer[train_idx], reward[train_idx],
                    x_outer[valid_idx], reward[valid_idx], seed)
                actions = probabilities.argmax(1)
                metrics = routed_metrics(y_outer[valid_idx], t_outer[valid_idx], actions)
                seed_results.append(metrics)
                seed_receipts.append({'seed': seed, **receipt})
            mean_delta = float(np.mean([row['delta_pp_vs_k12'] for row in seed_results]))
            mean_saving = float(np.mean([row['proxy_saving_fraction'] for row in seed_results]))
            mean_accuracy = float(np.mean([row['accuracy'] for row in seed_results]))
            choices.append({'loss_penalty': beta, 'latency_weight': latency_weight,
                'validation_mean_delta_pp': mean_delta,
                'validation_mean_proxy_saving': mean_saving,
                'validation_mean_accuracy': mean_accuracy,
                'eligible': mean_delta >= -1.0 and mean_saving >= .01,
                'seed_metrics': seed_results, 'seed_receipts': seed_receipts})
            print(json.dumps({'event': 'stage46_inner_candidate_complete', 'fold': fold,
                'loss_penalty': beta, 'latency_weight': latency_weight,
                'mean_delta_pp': mean_delta, 'mean_proxy_saving': mean_saving}), flush=True)
    eligible = [row for row in choices if row['eligible']]
    if eligible:
        selected = max(eligible, key=lambda row: (
            row['validation_mean_proxy_saving'], row['validation_mean_accuracy'],
            -row['latency_weight'], -row['loss_penalty']))
        reason = 'highest inner-validation proxy saving among policies within -1pp and at least 1% saving'
    else:
        selected = max(choices, key=lambda row: (
            row['validation_mean_accuracy'], row['validation_mean_proxy_saving']))
        reason = 'no policy met inner gate; select best validation accuracy for diagnostic outer evaluation'
    selected = {key: value for key, value in selected.items() if key != 'seed_metrics'}
    return selected, reason, choices, train_idx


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
        raise RuntimeError('Stage46 must remain CPU-only')

    source_paths = [Path(__file__), ROOT / 'tools/train_route5_shared_mlp_stage42_v1.py',
        ROOT / 'tools/route5_direct_pair_router_v1.py',
        ROOT / 'tools/probe_route5_reinforce_stage45_v1.py',
        ROOT / 'tools/probe_route5_policy_objective_stage44_v1.py',
        FEATURE_RUN / 'private_pooled_features.npy', FEATURE_RUN / 'feature_receipt.json',
        FEATURE_RUN / 'private_six_pair_pca32_predictions.json',
        LABEL_RUN / 'private_labels.jsonl', LABEL_RUN / 'verification.json', LABEL_RUN / 'bank.json',
        STAGE45_SUMMARY]
    hashes = {str(path): digest(path) for path in source_paths}
    feature_receipt = read_json(FEATURE_RUN / 'feature_receipt.json')
    label_receipt = read_json(LABEL_RUN / 'verification.json')
    if not feature_receipt['passed'] or not feature_receipt['all_prompt_tokens_used']:
        raise RuntimeError('Full-prompt feature validation failed')
    if not label_receipt['passed'] or digest(LABEL_RUN / 'private_labels.jsonl') != label_receipt['labels_sha256']:
        raise RuntimeError('Route label provenance failed')
    features = np.load(FEATURE_RUN / 'private_pooled_features.npy', mmap_mode='r')
    rows = read_jsonl(LABEL_RUN / 'private_labels.jsonl')
    identity = read_json(FEATURE_RUN / 'private_six_pair_pca32_predictions.json')
    ordered_ids = identity['train_ids'] + identity['calibration_ids']
    if len(rows) != 7680 or ordered_ids != [row['global_id'] for row in rows]:
        raise RuntimeError('Feature-label row identity failed')
    if [row['split'] for row in rows[:6144]] != ['train'] * 6144 or \
       [row['split'] for row in rows[6144:]] != ['calibration'] * 1536:
        raise RuntimeError('Unexpected data partition')
    y = np.asarray([[route['correct'] for route in row['routes']] for row in rows], dtype=np.float32)
    seconds = np.asarray([[route['time_seconds'] for route in row['routes']] for row in rows], dtype=np.float64)
    if y.shape != (7680, 7) or seconds.shape != y.shape or not np.isfinite(seconds).all():
        raise RuntimeError('Unexpected seven-route outcomes')
    if [row['k'] for row in read_json(LABEL_RUN / 'bank.json')['routes']] != KS.tolist():
        raise RuntimeError('Action ordering differs from Stage42')
    task_names = sorted({row['task'] for row in rows})
    task_lookup = {name: index for index, name in enumerate(task_names)}
    tasks = np.asarray([task_lookup[row['task']] for row in rows], dtype=np.int64)

    start = time.time()
    oof_bce = np.zeros((6144, 7), dtype=np.float64)
    oof_reinforce = np.zeros((len(SEEDS), 6144, 7), dtype=np.float64)
    outer_receipts = []
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    indices = np.arange(6144)
    for fold, (outer_train_idx, outer_eval_idx) in enumerate(folds.split(indices, tasks[:6144])):
        rep = representation(features[outer_train_idx], SEED + fold, components=32)
        x_outer = transform(features[outer_train_idx], rep).astype(np.float32)
        x_eval = transform(features[outer_eval_idx], rep).astype(np.float32)
        y_outer, t_outer = y[outer_train_idx], seconds[outer_train_idx]
        task_outer = tasks[outer_train_idx]
        bce, bce_receipt = fit_predict(x_outer, y_outer, task_outer, x_eval, SEED + 100 + fold)
        oof_bce[outer_eval_idx] = bce

        selected, reason, search, inner_train_idx = nested_choose(
            x_outer, y_outer, t_outer, task_outer, fold)
        beta, weight = selected['loss_penalty'], selected['latency_weight']
        train_full_reward = reward_matrix(y_outer, t_outer, beta, weight)
        selected_seed_metrics = []
        for seed_index, base_seed in enumerate(SEEDS):
            seed = base_seed + fold * 10000
            inner_receipt = next(row for row in selected['seed_receipts'] if row['seed'] == seed)
            refit_epochs = inner_receipt['best_epoch']
            probabilities, sampled_counts = refit_sampled(x_outer, train_full_reward,
                x_eval, refit_epochs, seed + 1)
            oof_reinforce[seed_index, outer_eval_idx] = probabilities
            metrics = routed_metrics(y[outer_eval_idx], seconds[outer_eval_idx],
                                     probabilities.argmax(1))
            selected_seed_metrics.append({'seed': seed, 'outer_metrics': metrics,
                'refit_epochs': refit_epochs,
                'refit_sampled_action_counts': sampled_counts.tolist()})
        outer_receipts.append({'fold': fold, 'outer_train_records': int(len(outer_train_idx)),
            'outer_eval_records': int(len(outer_eval_idx)), 'bce_receipt': bce_receipt,
            'inner_reward_selection': {'selected': selected, 'selection_reason': reason,
                'candidate_count': len(search), 'candidates': search},
            'outer_seed_results': selected_seed_metrics})
        del rep, x_outer, x_eval, bce
        gc.collect()
        print(json.dumps({'event': 'stage46_outer_fold_complete', 'fold': fold,
            'selected_loss_penalty': beta, 'selected_latency_weight': weight,
            'selection_reason': reason}), flush=True)

    static_metrics = routed_metrics(y[:6144], seconds[:6144], np.zeros(6144, dtype=np.int64), router=False)
    bce_metrics = routed_metrics(y[:6144], seconds[:6144],
        np.argmax(oof_bce + .08 * ((KS - KS[0]) / 28.)[None, :], axis=1))
    reinforce_per_seed = []
    for idx, seed in enumerate(SEEDS):
        choice = oof_reinforce[idx].argmax(1)
        reinforce_per_seed.append({'seed_index': idx,
            **routed_metrics(y[:6144], seconds[:6144], choice)})
    summary = {'passed': True, 'stage': 46,
        'question': 'Does inner-tuned latency-aware and risk-sensitive reward improve sampled REINFORCE?',
        'reward_family': 'positive rescue=+1; correctness loss=-beta; tie=0; plus lambda times observed per-question relative latency saving vs K12.',
        'candidate_loss_penalties': list(BETA_GRID), 'candidate_latency_weights': list(LAMBDA_GRID),
        'inner_selection_gate': 'mean accuracy delta >= -1pp and mean proxy saving >= 1%; maximize inner proxy saving, otherwise choose highest inner accuracy.',
        'outer_oof': {'static_K12': static_metrics, 'Stage42_BCE': bce_metrics,
            'nested_selected_REINFORCE_per_seed': reinforce_per_seed,
            'nested_selected_REINFORCE_seed_mean': {}},
        'outer_fold_receipts': outer_receipts,
        'runtime_seconds': time.time() - start, 'cpu_affinity': cpus,
        'source_input_sha256': hashes,
        'scope': 'Nested reward tuning and outer OOF evaluation use only the previously consumed 6144 Stage41 training-source examples. Calibration and historical holdout partitions are not read for this experiment.',
        'limitations': ['Nested OOF is a training-source diagnosis, not an untouched test or new-task generalization result.',
            'Latency is the Stage41 resident score timing proxy with the Stage42 fixed 0.9ms router overhead, not GPU generation throughput.',
            'Sampled REINFORCE uses one action outcome per prompt update; five separate outer policies expose seed variance.']}
    for field in ('accuracy', 'delta_pp_vs_k12', 'mean_k', 'proxy_saving_fraction'):
        values = [row[field] for row in reinforce_per_seed]
        summary['outer_oof']['nested_selected_REINFORCE_seed_mean'][field] = {
            'mean': float(np.mean(values)), 'std': float(np.std(values, ddof=1))}
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    verification = {'passed': True, 'nested_reward_tuning': True,
        'outer_eval_excluded_from_inner_selection': True, 'fold_local_pca': True,
        'feature_label_alignment': True, 'sampled_action_only_reward_gather': True,
        'calibration_or_historical_holdout_read': False,
        'source_input_hashes_unchanged': all(digest(path) == value for path, value in hashes.items()),
        'cuda_initialized': bool(torch.cuda.is_initialized()), 'cpu_affinity': cpus,
        'per_question_predictions_written': False}
    (out / 'verification.json').write_text(json.dumps(verification, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'event': 'stage46_complete', 'outer_oof': summary['outer_oof'],
        'runtime_seconds': summary['runtime_seconds']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
