"""One bounded CPU policy-learning pilot after the negative Stage39 gate.

No holdout access, threshold search, seed selection or GPU use. The timing
outputs are estimates from old training-label timings, never measured speedup.
"""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import argparse
import json
from pathlib import Path
import time
import traceback
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from route5_accuracy_router_v2 import read_rows, sha256, save_json
from route5_light_router_v1 import representation, transform
from route5_constrained_gate_v1 import fit_gate, predict_gate

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / 'runs/stage36_expansion_20261207_01_training'
FEATURES = ROOT / 'runs/stage38_direct_pair_20261208_01'
PREVIOUS = ROOT / 'runs/stage39_context_soft_20261208_01_training'
SEEDS = (579, 580, 581)
ARMS = ('embedding', 'constant', 'length')
ROUTING_SECONDS = .0009


def load(path):
    return json.loads(Path(path).read_text())


def require(value, message):
    if not value:
        raise ValueError(message)


def quantities(rows):
    y = np.asarray([r['correct'][:2] for r in rows], dtype=float)
    times = np.asarray([r['cost_seconds'][:2] for r in rows], dtype=float)
    require(y.shape == times.shape == (len(rows), 2), 'Wrong route dimensions')
    require(np.isin(y, (0, 1)).all() and np.isfinite(times).all() and (times > 0).all(), 'Bad labels or costs')
    for row, cost in zip(rows, times):
        for index, k in enumerate((12, 16)):
            route = row['routes'][index]
            require(route['index'] == index and route['k'] == k and route['correct'] == row['correct'][index], 'Wrong route metadata')
            require(route['time_seconds'] == cost[index], 'Cost metadata mismatch')
    return y, times


def describe(rows, action, overhead, old_score):
    y, costs = quantities(rows)
    n = len(rows); action = np.asarray(action); overhead = np.asarray(overhead, dtype=float)
    require(action.shape == overhead.shape == (n,) and np.isin(action, (0, 1)).all(), 'Bad policy arrays')
    require(np.isfinite(overhead).all() and (overhead >= 0).all(), 'Bad overhead array')
    action = action.astype(int)
    delta = y[:, 1] - y[:, 0]; chosen = action == 1
    count = int(chosen.sum()); change = float(delta[chosen].sum())
    base_time = float(costs[:, 0].sum())
    policy_time = float(costs[np.arange(n), action].sum() + overhead.sum())
    tasks = np.asarray([r['task'] for r in rows])
    matched, matched_saved, per_task = 0., 0., {}
    for task in sorted(set(tasks.tolist())):
        mask = tasks == task; switched = int((mask & chosen).sum())
        expected = switched * float(delta[mask].mean())
        matched += expected
        matched_saved += switched * float((costs[mask, 0] - costs[mask, 1]).mean())
        per_task[task] = {'records': int(mask.sum()), 'switched': switched,
            'net_correct_change': float(delta[mask & chosen].sum()), 'matched_random_expected_change': expected}
    old_choice = np.zeros(n, dtype=bool)
    old_choice[np.argsort(-np.asarray(old_score), kind='stable')[:count]] = True
    old_change = float(delta[old_choice].sum())
    diagnostic_overhead = n * ROUTING_SECONDS if count else 0.
    old_time = float(np.where(old_choice, costs[:, 1], costs[:, 0]).sum() + diagnostic_overhead)
    random_time = base_time - matched_saved + diagnostic_overhead
    checks = {'multiple_routes': 0 < count < n,
        'accuracy_loss_at_most_1pp': change / n >= -.01,
        'estimated_saving_at_least_1percent': (base_time - policy_time) / base_time >= .01,
        'beats_task_matched_random_correctness': change > matched,
        'beats_old_score_matched_count_correctness': change > old_change}
    return {'records': n, 'switched': count, 'coverage': count / n,
        'baseline_correct': int(y[:, 0].sum()), 'correct': int(y[:, 0].sum() + change),
        'accuracy_percent': 100 * float(y[:, 0].sum() + change) / n,
        'delta_pp': 100 * change / n, 'net_correct_change': change,
        'gain': int((delta[chosen] == 1).sum()), 'loss': int((delta[chosen] == -1).sum()),
        'mean_k': 12 + 4 * count / n,
        'estimated_static_seconds': base_time, 'estimated_policy_seconds': policy_time,
        'estimated_saving_percent': 100 * (base_time - policy_time) / base_time,
        'assumed_router_seconds_total': float(overhead.sum()),
        'task_matched_random_expected_change': matched,
        'global_matched_random_expected_change': count * float(delta.mean()),
        'task_matched_random_estimated_seconds': random_time,
        'old_score_same_count_net_change': old_change, 'old_score_same_count_estimated_seconds': old_time,
        'per_task': per_task, 'checks': checks, 'passes': all(checks.values()),
        'cost_is_proxy': True, 'comparators_are_retrospective_diagnostics': True}


def length_features(rows, fit_rows):
    fit = np.log1p([r['prompt_tokens'] for r in fit_rows])
    mean, scale = float(fit.mean()), max(float(fit.std()), 1e-6)
    value = (np.log1p([r['prompt_tokens'] for r in rows]) - mean) / scale
    return np.column_stack((value, value ** 2)), {'log_length_mean': mean, 'log_length_std': scale}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stage39-gate', type=Path, required=True)
    args = parser.parse_args()
    cpus = sorted(os.sched_getaffinity(0)); require(len(cpus) <= 2, 'CPU pilot at most two cores')
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    prior_gate = load(args.stage39_gate)
    require(prior_gate['passed'] and prior_gate['eligible_arms'] == [], 'Stage40 is conditional on negative Stage39')
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__)] + [ROOT / 'tools' / p for p in ('route5_constrained_gate_v1.py',
        'route5_accuracy_router_v2.py', 'route5_light_router_v1.py', 'route5_direct_pair_metrics_v1.py')]
    source_hashes = {str(p): sha256(p) for p in sources}
    paths = [LABELS / 'private_train_n6144_labels.jsonl', LABELS / 'private_calibration_labels.jsonl',
        LABELS / 'verification.json', FEATURES / 'private_pooled_features.npy', FEATURES / 'feature_receipt.json',
        FEATURES / 'private_six_pair_pca32_predictions.json', FEATURES / 'verification.json',
        PREVIOUS / 'private_embedding_hard_predictions.json', PREVIOUS / 'summary.json', PREVIOUS / 'verification.json',
        PREVIOUS / 'protocol.json', LABELS / 'n6144/protocol.json',
        args.stage39_gate.resolve(), ROOT / 'analysis/STAGE40_CONSTRAINED_GATE_PROTOCOL_20261208.zh-CN.md']
    input_hashes = {str(p): sha256(p) for p in paths}
    try:
        for folder in (LABELS, FEATURES, PREVIOUS): require(load(folder / 'verification.json')['passed'], 'Prior evidence not verified')
        historical = load(LABELS / 'n6144/protocol.json')['inputs_sha256']
        historical.update(load(PREVIOUS / 'protocol.json')['inputs_sha256'])
        for path, expected in historical.items():
            require(sha256(path) == expected, 'Historical input provenance changed: ' + path)
        for path, expected in prior_gate['evidence_sha256'].items():
            require(sha256(path) == expected, 'Stage39 gate provenance changed: ' + path)
        require(sha256(FEATURES / 'private_pooled_features.npy') == load(FEATURES / 'feature_receipt.json')['pooled_sha256'], 'Pooled cache changed')
        train, cal = read_rows(paths[0]), read_rows(paths[1])
        require(len(train) == 6144 and len(cal) == 1536, 'Wrong partition counts')
        require(all(r['split'] == 'train' for r in train) and all(r['split'] == 'calibration' for r in cal), 'Wrong partition names')
        for key in ('global_id', 'content_sha256', 'router_input_sha256'):
            require(not {r[key] for r in train} & {r[key] for r in cal}, 'Partition overlap')
        reference = load(FEATURES / 'private_six_pair_pca32_predictions.json')
        old = load(PREVIOUS / 'private_embedding_hard_predictions.json')
        ids, calids = [r['global_id'] for r in train], [r['global_id'] for r in cal]
        require(reference['train_ids'] == old['train_ids'] == ids and reference['calibration_ids'] == old['calibration_ids'] == calids, 'Cache ordering differs')
        old_oof = np.asarray(old['oof_scores']); old_cal = np.asarray(old['calibration_scores'])
        old_oof = old_oof[:, 1] - old_oof[:, 0]; old_cal = old_cal[:, 1] - old_cal[:, 0]
        from route5_direct_pair_metrics_v1 import summarize_predictions
        old_arm, = [r for r in load(PREVIOUS / 'summary.json')['arms'] if r['arm'] == 'embedding_hard']
        for rows, score, split in ((train, old_oof, 'oof'), (cal, old_cal, 'calibration')):
            replay = summarize_predictions(rows, score)
            for key in ('gain_vs_loss_auc', 'expected_delta_mse', 'top_delta_coverage'):
                require(replay[key] == old_arm[split][key], 'Old prediction evidence mismatch: ' + split + key)
        raw = np.load(FEATURES / 'private_pooled_features.npy', allow_pickle=False)
        require(raw.shape == (7680, 15361) and np.isfinite(raw).all(), 'Bad pooled features')
        x, xc = raw[:len(train)], raw[len(train):]
        y, costs = quantities(train); quantities(cal)
        delta = y[:, 1] - y[:, 0]
        folds = list(StratifiedKFold(3, shuffle=True, random_state=579).split(x, [r['task'] for r in train]))
        save_json(out / 'protocol.json', {'stage': 40, 'source_sha256': source_hashes, 'input_sha256': input_hashes,
            'cpu_ids': cpus, 'seeds': list(SEEDS), 'arms': list(ARMS), 'train_records': len(train),
            'calibration_records': len(cal), 'primary_seed': 579, 'holdout_parsed_or_scored': False,
            'selection': 'Fit partition only fixed hard-feasible checkpoints; no OOF/cal selection',
            'cost_scope': 'Historical training-label median3 plus fixed 900us router; no measured speedup',
            'threshold': 'strict probability > 0.5, tie K12', 'created_unix': time.time()})
        buffers = {(arm, seed): {'action': np.full(len(train), -1, dtype=int),
            'probability': np.full(len(train), np.nan), 'overhead': np.zeros(len(train)), 'folds': []}
            for arm in ARMS for seed in SEEDS}
        for fold, (fit, valid) in enumerate(folds):
            rep = representation(x[fit], 579 + fold)
            foldrows = [train[i] for i in fit]; validrows = [train[i] for i in valid]
            features = {'embedding': (transform(x[fit], rep), transform(x[valid], rep)),
                'constant': (np.empty((len(fit), 0)), np.empty((len(valid), 0))),
                'length': (length_features(foldrows, foldrows)[0], length_features(validrows, foldrows)[0])}
            for arm in ARMS:
                zfit, zvalid = features[arm]
                for seed in SEEDS:
                    model = fit_gate(zfit, delta[fit], costs[fit], seed)
                    prediction = predict_gate(zvalid, model)
                    state = buffers[(arm, seed)]
                    state['action'][valid] = prediction['action']; state['probability'][valid] = prediction['probability']
                    state['overhead'][valid] = 0. if model['fallback'] else ROUTING_SECONDS
                    state['folds'].append({'fold': fold, 'model': model})
                    print(json.dumps({'event': 'stage40_fold', 'arm': arm, 'seed': seed, 'fold': fold,
                        'fallback': model['fallback'], 'selected_step': model['selected_step']}), flush=True)
            del rep, features
        rep = representation(x, 579)
        z, zc = transform(x, rep), transform(xc, rep)
        lz, length_contract = length_features(train, train); lzc, _ = length_features(cal, train)
        results = []
        for arm in ARMS:
            fitx, calx = (z, zc) if arm == 'embedding' else ((lz, lzc) if arm == 'length'
                else (np.empty((len(train), 0)), np.empty((len(cal), 0))))
            for seed in SEEDS:
                model = fit_gate(fitx, delta, costs, seed)
                prediction = predict_gate(calx, model); state = buffers[(arm, seed)]
                require(np.isfinite(state['probability']).all() and np.isin(state['action'], (0, 1)).all(), 'Missing OOF')
                overhead = np.full(len(cal), 0. if model['fallback'] else ROUTING_SECONDS)
                oof = describe(train, state['action'], state['overhead'], old_oof)
                calibration = describe(cal, prediction['action'], overhead, old_cal)
                checkpoint = {'arm': arm, 'seed': seed, 'model': model, 'feature_source': 'full_embedding_pool',
                    'threshold': .5, 'source_sha256': source_hashes, 'holdout_parsed_or_scored': False}
                if arm == 'embedding':
                    weight = np.asarray(model['weight'])
                    checkpoint['raw_weight'] = (weight @ rep['weight']).tolist()
                    checkpoint['raw_bias'] = float(model['bias'] + weight @ rep['bias'])
                    if not model['fallback']:
                        latent_logits = calx @ weight + model['bias']
                        folded_logits = xc @ np.asarray(checkpoint['raw_weight']) + checkpoint['raw_bias']
                        require(np.allclose(latent_logits, folded_logits, rtol=1e-7, atol=1e-7), 'Folded score mismatch')
                        require(np.array_equal(folded_logits > 0, prediction['action'].astype(bool)), 'Folded actions differ')
                elif arm == 'length': checkpoint['length_contract'] = length_contract
                cp = out / f'private_{arm}_seed{seed}.json'; save_json(cp, checkpoint)
                save_json(out / f'private_{arm}_seed{seed}_predictions.json', {'train_ids': ids,
                    'calibration_ids': calids, 'oof_actions': state['action'].tolist(),
                    'oof_probabilities': state['probability'].tolist(), 'oof_overhead': state['overhead'].tolist(),
                    'calibration_actions': prediction['action'].tolist(),
                    'calibration_probabilities': prediction['probability'].tolist(), 'fold_models': state['folds']})
                result = {'arm': arm, 'seed': seed, 'fallback': model['fallback'], 'selected_step': model['selected_step'],
                    'checkpoint_sha256': sha256(cp), 'oof': oof, 'calibration': calibration,
                    'passes': oof['passes'] and calibration['passes']}
                results.append(result)
                print(json.dumps({'event': 'stage40_arm_complete', 'arm': arm, 'seed': seed,
                    'calibration_delta_pp': calibration['delta_pp'], 'calibration_estimated_saving_percent': calibration['estimated_saving_percent'],
                    'passes': result['passes']}), flush=True)
        gate = all(r['passes'] for r in results if r['arm'] == 'embedding')
        for path, expected in {**source_hashes, **input_hashes}.items(): require(sha256(path) == expected, 'Source/input changed')
        require(not torch.cuda.is_initialized(), 'GPU unexpectedly initialized')
        save_json(out / 'summary.json', {'passed': True, 'arms': results,
            'embedding_all_three_seeds_gate': gate, 'cost_is_proxy': True, 'actual_speedup_measured': False,
            'holdout_parsed_or_scored': False, 'all_arms_and_seeds_retained': True,
            'completed_unix': time.time()})
        save_json(out / 'verification.json', {'passed': True, 'cpu_ids': cpus, 'cpu_only': True,
            'all_sources_inputs_preserved': True, 'fold_local_representation': True,
            'fit_only_checkpoint_selection': True, 'calibration_threshold_tuning': False,
            'holdout_parsed_or_scored': False, 'all_arms_and_seeds_retained': True})
        print(json.dumps({'event': 'stage40_complete', 'out': str(out), 'embedding_gate': gate}), flush=True)
    except BaseException:
        save_json(out / 'failure.json', {'traceback': traceback.format_exc(), 'unix': time.time()})
        raise


if __name__ == '__main__':
    main()
