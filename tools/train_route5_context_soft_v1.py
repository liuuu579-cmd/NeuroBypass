"""Stage39 controlled two-by-two train/cal pilot: context and dense supervision.

All arms use the original six-pair head, PCA32, folds and hard-delta CV metric.
Soft margin labels are training weights, not correctness probabilities. No holdout.
"""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import argparse
import gc
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from route5_accuracy_router_v2 import OBSERVATION, read_rows, row_targets, save_json, sha256
from route5_light_router_v1 import (STRENGTHS, representation, transform, fit_head,
    head_scores, relative_mse, relative_scores)
from route5_soft_pair_core_v1 import margin_scales, soft_pair_targets, fit_soft, validate_margins
from route5_direct_pair_metrics_v1 import summarize_predictions

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / 'runs/stage36_expansion_20261207_01_training'
POOLED = ROOT / 'runs/stage38_direct_pair_20261208_01'
ARMS = ('embedding_hard', 'embedding_soft', 'hidden2_hard', 'hidden2_soft')
SEED = 579


def load(path):
    return json.loads(Path(path).read_text())


def require(value, message):
    if not value:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--context-run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cpus = sorted(os.sched_getaffinity(0)); require(len(cpus) <= 2, 'CPU pilot allows at most two cores')
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=False)
    source_paths = [Path(__file__)] + [ROOT / 'tools' / name for name in (
        'route5_soft_pair_core_v1.py', 'route5_light_router_v1.py',
        'route5_accuracy_router_v2.py', 'route5_direct_pair_metrics_v1.py')]
    sources = {str(p): sha256(p) for p in source_paths}
    train_path = TRAINING / 'private_train_n6144_labels.jsonl'
    cal_path = TRAINING / 'private_calibration_labels.jsonl'
    old_predictions = TRAINING / 'n6144/private_light_pairwise_predictions.json'
    old_summary = TRAINING / 'n6144/training_summary.json'
    context = args.context_run.resolve()
    inputs = {str(p): sha256(p) for p in (train_path, cal_path, old_predictions, old_summary,
        POOLED / 'feature_receipt.json', POOLED / 'private_pooled_features.npy',
        POOLED / 'private_six_pair_pca32_predictions.json', POOLED / 'verification.json',
        context / 'private_context_all.npz', context / 'summary.json', context / 'verification.json', context / 'protocol.json')}
    try:
        require(load(TRAINING / 'verification.json')['passed'] and load(POOLED / 'verification.json')['passed'], 'Prior training not verified')
        require(load(context / 'verification.json')['passed'] and load(context / 'status.json')['exit_code'] == 0, 'Context extraction incomplete')
        context_summary = load(context / 'summary.json')
        require(context_summary['passed'] and not context_summary['probe'] and context_summary['records'] == 7680,
            'Wrong context extraction scope')
        require(sha256(context / 'private_context_all.npz') == context_summary['pooled_sha256'], 'Context features changed')
        context_protocol = load(context / 'protocol.json')
        for path, digest in {**context_protocol['source_sha256'], **context_protocol['input_sha256']}.items():
            require(sha256(path) == digest, 'Context provenance changed: ' + path)
        require(sha256(POOLED / 'private_pooled_features.npy') == load(POOLED / 'feature_receipt.json')['pooled_sha256'], 'Old pooled features changed')
        train, cal = read_rows(train_path), read_rows(cal_path)
        require(len(train) == 6144 and len(cal) == 1536, 'Wrong input counts')
        require(all(r['split'] == 'train' for r in train) and all(r['split'] == 'calibration' for r in cal), 'Wrong input partitions')
        for key in ('global_id', 'content_sha256', 'router_input_sha256'):
            require(not {r[key] for r in train} & {r[key] for r in cal}, 'Train/cal overlap')
        require(validate_margins(train + cal).shape == (7680, 4), 'Margin contract failed')
        ids = [r['global_id'] for r in train + cal]
        reference = load(POOLED / 'private_six_pair_pca32_predictions.json')
        require(reference['train_ids'] + reference['calibration_ids'] == ids, 'Embedding feature ordering mismatch')
        raw_embedding = np.load(POOLED / 'private_pooled_features.npy', allow_pickle=False)
        with np.load(context / 'private_context_all.npz', allow_pickle=False) as feature:
            require(feature['ids'].tolist() == ids, 'Context feature ordering mismatch')
            require(feature['splits'].tolist() == [r['split'] for r in train + cal], 'Context split metadata mismatch')
            require(feature['tasks'].tolist() == [r['task'] for r in train + cal], 'Context task metadata mismatch')
            raw_context = feature['raw'].astype(np.float64)
        require(raw_embedding.shape == raw_context.shape == (7680, 15361), 'Wrong pooled dimensions')
        require(np.isfinite(raw_embedding).all() and np.isfinite(raw_context).all(), 'Nonfinite features')
        save_json(out / 'protocol.json', {'stage': 39, 'source_sha256': sources, 'inputs_sha256': inputs,
            'arms': list(ARMS), 'training_records': 6144, 'calibration_records': 1536,
            'cpu_ids': cpus, 'gpu_training': False, 'seed': SEED, 'strengths': list(STRENGTHS),
            'pca_components': 32, 'cv_folds': 3, 'selection': 'Original six-pair hard-correctness relative MSE for every arm; train-only folds, strongest regularization on exact tie',
            'soft_targets': 'Fit-fold task median absolute margin across four routes; sigmoid margins; soft loss/tie/gain pair weights. No target-temperature search.',
            'oof_scope': 'Development OOF used for regularization selection; not nested unbiased evaluation.',
            'calibration_scope': 'Previously used development calibration, not a new final test.',
            'holdout_parsed_or_scored': False, 'deployment_policy_selected': False,
            'created_unix': time.time()})
        y, yc = row_targets(train), row_targets(cal)
        strata = np.asarray([r['task'] for r in train])
        folds = list(StratifiedKFold(3, shuffle=True, random_state=SEED).split(y, strata))
        save_json(out / 'private_folds.json', [{'fold': n, 'fit_ids': [train[i]['global_id'] for i in fit],
            'validation_ids': [train[i]['global_id'] for i in valid]} for n, (fit, valid) in enumerate(folds)])
        results, fold_scales = [], []
        for mode, raw in (('embedding', raw_embedding), ('hidden2', raw_context)):
            x, xc = raw[:len(train)], raw[len(train):]
            cv = {target: {s: [] for s in STRENGTHS} for target in ('hard', 'soft')}
            oof = {target: {s: np.full(y.shape, np.nan) for s in STRENGTHS} for target in ('hard', 'soft')}
            for fold, (fit, valid) in enumerate(folds):
                rep = representation(x[fit], SEED + fold)
                zfit, zvalid = transform(x[fit], rep), transform(x[valid], rep)
                rowsfit = [train[i] for i in fit]
                scales = margin_scales(rowsfit)
                if mode == 'embedding': fold_scales.append({'fold': fold, 'scales': scales})
                soft = soft_pair_targets(rowsfit, scales)
                for target in ('hard', 'soft'):
                    arm = f'{mode}_{target}'
                    for strength in STRENGTHS:
                        weights, status = (fit_head(zfit, y[fit], 'light_pairwise', strength)
                            if target == 'hard' else fit_soft(zfit, soft, strength))
                        predictions = head_scores(zvalid, weights, 'light_pairwise')
                        error = relative_mse(y[valid], predictions)
                        cv[target][strength].append(error); oof[target][strength][valid] = predictions
                        print(json.dumps({'event': 'stage39_cv', 'arm': arm, 'fold': fold,
                            'strength': strength, 'actual_relative_mse': error, **status}), flush=True)
                del rep, zfit, zvalid; gc.collect()
            rep = representation(x, SEED)
            z, zc = transform(x, rep), transform(xc, rep)
            scales = margin_scales(train); soft = soft_pair_targets(train, scales)
            for target in ('hard', 'soft'):
                arm = f'{mode}_{target}'
                strength = min(STRENGTHS, key=lambda s: (float(np.mean(cv[target][s])), -s))
                weights, status = (fit_head(z, y, 'light_pairwise', strength)
                    if target == 'hard' else fit_soft(z, soft, strength))
                predictions = head_scores(zc, weights, 'light_pairwise')
                pooled_oof = oof[target][strength]; require(np.isfinite(pooled_oof).all(), 'Missing OOF')
                weight = weights[:-1].T @ rep['weight']; bias = weights[-1] + weights[:-1].T @ rep['bias']
                record = {'kind': 'light_pairwise', 'weight': torch.tensor(weight, dtype=torch.float32),
                    'bias': torch.tensor(bias, dtype=torch.float32), 'observation_version': OBSERVATION,
                    'feature_source': mode, 'target_source': target, 'input_dim': 5120,
                    'source_sha256': sources, 'strength': strength, 'scales': scales,
                    'selection': 'Train-only threefold actual six-pair delta MSE', 'pca_components': 32}
                checkpoint = out / f'private_{arm}.pth'
                with checkpoint.open('xb') as stream: torch.save(record, stream)
                with torch.inference_mode():
                    logits = torch.nn.functional.linear(torch.tensor(xc, dtype=torch.float32), record['weight'], record['bias'])
                    probability = logits.reshape(len(cal), 6, 3).softmax(-1).numpy()
                replay = relative_scores(probability[:, :, 2] - probability[:, :, 0])
                folded_error = float(np.max(np.abs(predictions - replay)))
                require(folded_error <= 5e-4, 'Folded predictions differ')
                historical = None
                if arm == 'embedding_hard':
                    old = load(old_predictions)
                    old_entry, = [r for r in load(old_summary)['arms'] if r['arm'] == 'light_pairwise']
                    require(old['calibration_ids'] == ids[len(train):], 'Historical ordering differs')
                    historical_error = float(np.max(np.abs(predictions - np.asarray(old['calibration_scores']))))
                    require(strength == old_entry['strength'] and historical_error <= 1e-6, 'Control failed historical replay')
                    historical = {'passed': True, 'maximum_error': historical_error, 'strength_identical': True}
                save_json(out / f'private_{arm}_predictions.json', {'train_ids': ids[:len(train)],
                    'calibration_ids': ids[len(train):], 'oof_scores': pooled_oof.tolist(),
                    'calibration_scores': predictions.tolist(),
                    'oof_by_strength': {str(s): oof[target][s].tolist() for s in STRENGTHS}})
                result = {'arm': arm, 'feature_source': mode, 'target_source': target, 'strength': strength,
                    'checkpoint': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint),
                    'cv_mse': {str(s): float(np.mean(cv[target][s])) for s in STRENGTHS},
                    'fit': status, 'folded_max_error': folded_error, 'historical_replay': historical,
                    'oof_relative_mse': relative_mse(y, pooled_oof),
                    'calibration_relative_mse': relative_mse(yc, predictions),
                    'oof': summarize_predictions(train, pooled_oof[:, 1] - pooled_oof[:, 0]),
                    'calibration': summarize_predictions(cal, predictions[:, 1] - predictions[:, 0],
                        reference_delta=float((y[:, 1] - y[:, 0]).mean()))}
                results.append(result)
                print(json.dumps({'event': 'stage39_arm_complete', 'arm': arm, 'strength': strength,
                    'calibration_gain_loss_auc': result['calibration']['gain_vs_loss_auc'],
                    'calibration_delta_mse': result['calibration']['expected_delta_mse']}), flush=True)
            del rep, z, zc; gc.collect()
        for path, digest in {**sources, **inputs}.items():
            require(sha256(path) == digest, 'Existing source/input changed')
        require(not torch.cuda.is_initialized(), 'CPU training initialized CUDA')
        save_json(out / 'summary.json', {'passed': True, 'arms': results, 'fold_scales': fold_scales,
            'records': {'train': 6144, 'calibration': 1536}, 'all_arms_retained': True,
            'holdout_parsed_or_scored': False, 'deployment_policy_selected': False,
            'scope': 'Train/cal development only; soft supervision is not observed correctness probability',
            'completed_unix': time.time()})
        save_json(out / 'verification.json', {'passed': True, 'cpu_ids': cpus, 'cpu_only': True,
            'sources_and_inputs_preserved': True, 'fold_local_pca_and_soft_scales': True,
            'historical_control_replayed': True, 'all_arms_retained': True,
            'holdout_parsed_or_scored': False, 'folded_predictions_verified': True})
        print(json.dumps({'event': 'stage39_training_complete', 'out': str(out)}), flush=True)
    except BaseException:
        save_json(out / 'failure.json', {'traceback': traceback.format_exc(), 'unix': time.time()})
        raise


if __name__ == '__main__':
    main()
