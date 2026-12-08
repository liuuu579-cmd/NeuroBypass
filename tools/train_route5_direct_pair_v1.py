"""Stage38 bounded train/cal diagnostic: direct K12->K16 versus six-pair routing.

Three retained arms, train-only threefold regularization, fold-local PCA.
No evaluation holdout is parsed, no deployed policy is selected. CPU only.
"""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import argparse
from collections import Counter, defaultdict
import gc
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from route5_accuracy_router_v2 import OBSERVATION, read_rows, row_targets, save_json, sha256
from route5_light_router_v1 import (STRENGTHS, fit_head, head_scores, pool_embeddings,
    relative_mse, transform)
from route5_direct_pair_router_v1 import (representation, fit_direct,
    head_probabilities, expected_delta, load_direct)
from route5_direct_pair_metrics_v1 import summarize_predictions

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / 'runs/stage36_expansion_20261207_01_training'
ARMS = ('six_pair_pca32', 'direct_pair_pca32', 'direct_pair_pca128')
SEED = 579


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(Path(path).read_text())


def stream_pool(rows, expected_hashes, out):
    """Load one cached full-token shard at a time, retaining only pooled arrays."""
    grouped = defaultdict(list)
    for index, row in enumerate(rows):
        grouped[row['feature_shard']].append((index, row))
    pooled = None
    checked = {}
    for number, (path, group) in enumerate(sorted(grouped.items())):
        require(path in expected_hashes and sha256(path) == expected_hashes[path], 'Feature shard changed')
        shard = torch.load(path, map_location='cpu', weights_only=True)
        require(shard['observation_version'] == OBSERVATION, 'Wrong full-prompt observation')
        for index, row in group:
            offset = row['feature_index']
            require(shard['global_ids'][offset] == row['global_id'], 'Feature ID mismatch')
            feature = shard['features'][offset]
            require(feature.ndim == 2 and len(feature) == row['prompt_tokens'] > 0, 'Truncated feature')
            with torch.inference_mode():
                value = pool_embeddings(feature).numpy()
            if pooled is None:
                pooled = np.empty((len(rows), len(value)), dtype=np.float64)
            pooled[index] = value
        checked[path] = expected_hashes[path]
        del shard
        if number % 32 == 0 or number + 1 == len(grouped):
            print(json.dumps({'event': 'stage38_pool', 'shards': number + 1, 'total': len(grouped)}), flush=True)
    require(pooled is not None and np.isfinite(pooled).all(), 'Invalid pooled inputs')
    with (out / 'private_pooled_features.npy').open('xb') as stream:
        np.save(stream, pooled, allow_pickle=False)
    save_json(out / 'feature_receipt.json', {'passed': True, 'feature_shards_sha256': checked,
        'pooled_sha256': sha256(out / 'private_pooled_features.npy'), 'shape': list(pooled.shape),
        'all_prompt_tokens_used': True, 'holdout_parsed_or_scored': False})
    return pooled


def fit_predict(arm, fit, valid, targets, strength):
    if arm == 'six_pair_pca32':
        weights, status = fit_head(fit, targets, 'light_pairwise', strength)
        prediction = head_scores(valid, weights, 'light_pairwise')
        return prediction[:, 1] - prediction[:, 0], weights, status, prediction
    weights, status = fit_direct(fit, targets[:, 1] - targets[:, 0], strength)
    probabilities = head_probabilities(valid, weights)
    return expected_delta(probabilities), weights, status, probabilities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cpus = sorted(os.sched_getaffinity(0))
    require(len(cpus) <= 2, 'CPU pilot must be launched with at most two cores')
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=False)
    paths = [Path(__file__)] + [ROOT / 'tools' / name for name in (
        'route5_direct_pair_router_v1.py', 'route5_direct_pair_metrics_v1.py',
        'route5_light_router_v1.py', 'route5_accuracy_router_v2.py')]
    sources = {str(p): sha256(p) for p in paths}
    train_path = TRAINING / 'private_train_n6144_labels.jsonl'
    cal_path = TRAINING / 'private_calibration_labels.jsonl'
    old_predictions = TRAINING / 'n6144/private_light_pairwise_predictions.json'
    old_summary = TRAINING / 'n6144/training_summary.json'
    inputs = {str(p): sha256(p) for p in (train_path, cal_path, TRAINING / 'n6144/protocol.json',
        old_predictions, old_summary)}
    parent = load(TRAINING / 'n6144/protocol.json')
    require(load(TRAINING / 'verification.json')['passed'], 'Stage36 training incomplete')
    for path, digest in parent['inputs_sha256'].items():
        require(sha256(path) == digest, 'Training input changed')
    require(sha256(ROOT / 'tools/route5_light_router_v1.py') == parent['source_sha256'], 'Original trainer changed')
    train, cal = read_rows(train_path), read_rows(cal_path)
    require(len(train) == 6144 and len(cal) == 1536, 'Wrong sample counts')
    require(all(r['split'] == 'train' for r in train) and all(r['split'] == 'calibration' for r in cal), 'Wrong splits')
    for field in ('global_id', 'content_sha256', 'router_input_sha256'):
        require(not {r[field] for r in train} & {r[field] for r in cal}, 'Overlapping train/cal inputs')
    save_json(out / 'protocol.json', {'stage': 38, 'source_sha256': sources, 'inputs_sha256': inputs,
        'arms': list(ARMS), 'training_records': len(train), 'calibration_records': len(cal),
        'cpu_ids': cpus, 'gpu_used': False, 'seed': SEED, 'strengths': list(STRENGTHS),
        'cv_folds': 3, 'pooling': 'Unchanged full token mean/std/half difference/log length',
        'selection': {'six_pair_pca32': 'Original train threefold six-pair relative MSE',
            'direct_pair': 'Train threefold K12->K16 expected-delta MSE; strongest regularization wins exact tie'},
        'oof_scope': 'Each prediction excludes its row from fitting and PCA; pooled OOF chooses regularization and is development evidence, not nested unbiased performance.',
        'calibration_scope': 'Previously used development calibration, not a fresh final test.',
        'holdout_parsed_or_scored': False, 'deployment_policy_selected': False,
        'coverage_fractions': [.1, .2, .3], 'estimated_router_seconds': .0009,
        'created_unix': time.time()})
    try:
        pooled = stream_pool(train + cal, parent['feature_shards_sha256'], out)
        raw, rawcal = pooled[:len(train)], pooled[len(train):]
        y, yc = row_targets(train), row_targets(cal)
        delta = y[:, 1] - y[:, 0]
        strata = np.asarray([r['task'] for r in train])
        folds = list(StratifiedKFold(3, shuffle=True, random_state=SEED).split(raw, strata))
        save_json(out / 'private_folds.json', [{'fold': n, 'fit_ids': [train[i]['global_id'] for i in fit],
            'validation_ids': [train[i]['global_id'] for i in valid]} for n, (fit, valid) in enumerate(folds)])
        oof = {arm: {s: np.full(len(train), np.nan) for s in STRENGTHS} for arm in ARMS}
        cv = {arm: {s: [] for s in STRENGTHS} for arm in ARMS}
        baselines = {name: np.full(len(train), np.nan) for name in ('global_prior', 'task_prior_diagnostic', 'length_prior')}
        for fold, (fit, valid) in enumerate(folds):
            baselines['global_prior'][valid] = delta[fit].mean()
            for task in sorted(set(strata)):
                baselines['task_prior_diagnostic'][valid[strata[valid] == task]] = delta[fit[strata[fit] == task]].mean()
            lengths = np.asarray([r['prompt_tokens'] for r in train])
            cuts = np.unique(np.quantile(lengths[fit], [.25, .5, .75]))
            bins = np.searchsorted(cuts, lengths, side='right')
            for j in range(len(cuts) + 1):
                selected = fit[bins[fit] == j]
                baselines['length_prior'][valid[bins[valid] == j]] = delta[selected].mean() if len(selected) else delta[fit].mean()
            for dim in (32, 128):
                rep = representation(raw[fit], SEED + fold, dim)
                zfit, zvalid = transform(raw[fit], rep), transform(raw[valid], rep)
                arms = ARMS[:2] if dim == 32 else ARMS[2:]
                for arm in arms:
                    for strength in STRENGTHS:
                        prediction, _, status, detail = fit_predict(arm, zfit, zvalid, y[fit], strength)
                        oof[arm][strength][valid] = prediction
                        error = relative_mse(y[valid], detail) if arm == 'six_pair_pca32' else float(np.mean((prediction - delta[valid])**2))
                        cv[arm][strength].append(error)
                        print(json.dumps({'event': 'stage38_cv', 'fold': fold, 'arm': arm,
                            'strength': strength, 'selection_mse': error, **status}), flush=True)
                del rep, zfit, zvalid; gc.collect()
        results = []
        for dim in (32, 128):
            rep = representation(raw, SEED, dim)
            z, zcal = transform(raw, rep), transform(rawcal, rep)
            for arm in (ARMS[:2] if dim == 32 else ARMS[2:]):
                strength = min(STRENGTHS, key=lambda s: (float(np.mean(cv[arm][s])), -s))
                cal_scores, weights, status, detail = fit_predict(arm, z, zcal, y, strength)
                folded_weight = weights[:-1].T @ rep['weight']
                folded_bias = weights[-1] + weights[:-1].T @ rep['bias']
                checkpoint = out / f'private_{arm}.pth'
                record = {'kind': 'light_pairwise' if arm == 'six_pair_pca32' else 'direct_pair',
                    'weight': torch.tensor(folded_weight, dtype=torch.float32),
                    'bias': torch.tensor(folded_bias, dtype=torch.float32), 'observation_version': OBSERVATION,
                    'pooling_source_sha256': sha256(ROOT / 'tools/route5_light_router_v1.py'),
                    'source_sha256': sources, 'input_dim': (raw.shape[1] - 1) // 3,
                    'strength': strength, 'components': dim, 'train_label_sha256': inputs[str(train_path)],
                    'selection': 'Train-only threefold; calibration not used for fitting or regularization'}
                with checkpoint.open('xb') as stream: torch.save(record, stream)
                with torch.inference_mode():
                    logits = torch.nn.functional.linear(torch.tensor(rawcal, dtype=torch.float32), record['weight'], record['bias'])
                    if arm == 'six_pair_pca32':
                        from route5_light_router_v1 import relative_scores
                        probs = logits.reshape(len(cal), 6, 3).softmax(-1).numpy()
                        projected = relative_scores(probs[:, :, 2] - probs[:, :, 0])
                        replay = projected[:, 1] - projected[:, 0]
                    else:
                        model = load_direct(checkpoint)
                        probs = logits.softmax(-1).numpy()
                        replay = expected_delta(probs)
                error = float(np.max(np.abs(cal_scores - replay)))
                require(error <= 5e-4, 'Folded FP32 prediction drift')
                require(np.isfinite(oof[arm][strength]).all(), 'Missing OOF predictions')
                historical_replay = None
                if arm == 'six_pair_pca32':
                    old = load(old_predictions)
                    require(old['calibration_ids'] == [r['global_id'] for r in cal], 'Historical calibration order changed')
                    old_scores = np.asarray(old['calibration_scores'])
                    old_entry, = [r for r in load(old_summary)['arms'] if r['arm'] == 'light_pairwise']
                    require(strength == old_entry['strength'], 'Original control regularization differs')
                    historical_error = float(np.max(np.abs(detail - old_scores)))
                    require(historical_error <= 1e-6, 'Original control prediction replay differs')
                    historical_replay = {'passed': True, 'max_prediction_error': historical_error,
                        'selected_strength_identical': True, 'historical_summary_sha256': inputs[str(old_summary)]}
                save_json(out / f'private_{arm}_predictions.json', {'train_ids': [r['global_id'] for r in train],
                    'calibration_ids': [r['global_id'] for r in cal], 'oof_delta': oof[arm][strength].tolist(),
                    'calibration_delta': cal_scores.tolist(), 'calibration_detail': detail.tolist(),
                    'oof_by_strength': {str(s): oof[arm][s].tolist() for s in STRENGTHS}})
                result = {'arm': arm, 'strength': strength, 'components': dim, 'fit': status,
                    'checkpoint': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint),
                    'cv_selection_mse': {str(s): float(np.mean(cv[arm][s])) for s in STRENGTHS},
                    'folded_float32_max_error': error,
                    'historical_control_replay': historical_replay,
                    'oof': summarize_predictions(train, oof[arm][strength]),
                    'calibration': summarize_predictions(cal, cal_scores, reference_delta=float(delta.mean()))}
                results.append(result)
                print(json.dumps({'event': 'stage38_arm_complete', 'arm': arm, 'strength': strength,
                    'folded_max_error': error}), flush=True)
            del rep, z, zcal; gc.collect()
        baseline_results = {}
        for name, scores in baselines.items():
            if name == 'global_prior':
                prediction = np.full(len(cal), delta.mean())
            elif name == 'task_prior_diagnostic':
                prediction = np.asarray([delta[strata == r['task']].mean() for r in cal])
            else:
                lengths = np.asarray([r['prompt_tokens'] for r in train])
                cuts = np.unique(np.quantile(lengths, [.25, .5, .75]))
                bins = np.searchsorted(cuts, lengths, side='right')
                means = [delta[bins == j].mean() if (bins == j).any() else delta.mean() for j in range(len(cuts) + 1)]
                prediction = np.asarray(means)[np.searchsorted(cuts, [r['prompt_tokens'] for r in cal], side='right')]
            baseline_results[name] = {'oof': summarize_predictions(train, scores),
                'calibration': summarize_predictions(cal, prediction)}
        for path, digest in {**sources, **inputs, **parent['feature_shards_sha256']}.items():
            require(sha256(path) == digest, 'Existing evidence changed: ' + path)
        require(not torch.cuda.is_initialized(), 'CPU pilot initialized CUDA')
        save_json(out / 'summary.json', {'passed': True, 'arms': results, 'baselines': baseline_results,
            'records': {'train': len(train), 'calibration': len(cal)}, 'all_arms_retained': True,
            'scope': 'Development diagnosis only; OOF regularization selection is not nested evaluation.',
            'holdout_parsed_or_scored': False, 'deployment_policy_selected': False, 'completed_unix': time.time()})
        save_json(out / 'verification.json', {'passed': True, 'cpu_only': True, 'cpu_ids': cpus,
            'source_input_feature_hashes_preserved': True, 'all_tokens_used': True,
            'fold_local_representation': True, 'holdout_parsed_or_scored': False,
            'all_arms_retained': True, 'folded_predictions_verified': True})
        print(json.dumps({'event': 'stage38_training_complete', 'out': str(out)}), flush=True)
    except BaseException:
        save_json(out / 'failure.json', {'traceback': traceback.format_exc(), 'unix': time.time()})
        raise


if __name__ == '__main__':
    main()
