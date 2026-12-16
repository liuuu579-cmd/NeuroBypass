"""Stage42 CPU-only shared nonlinear Route5 capacity probe.

Uses Stage38 verified full-prompt pooled features and Stage41 seven-route labels.
The shared MLP predicts correctness for all routes; all policies are selected
on TRAIN OOF only and checked once on the already-used development calibration
split. This program never loads holdout data and writes aggregates only.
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


ROOT = Path(__file__).resolve().parents[1]
FEATURE_RUN = ROOT / 'runs/stage38_direct_pair_20261208_01'
LABEL_RUN = ROOT / 'runs/stage41_fine_20261209_01_labels_main'
LINEAR_RUN = ROOT / 'runs/stage41_fine_20261209_01_router_cpu'
KS = np.array([12, 14, 16, 18, 20, 22, 24], dtype=np.int64)
LAMBDAS = (0., .01, .02, .04, .08, .16, .32, .64, 1.28, 2.56)
SEED = 420579
OVERHEAD = .0009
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


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                                     allow_nan=False) + '\n')


def make_model():
    return torch.nn.Sequential(
        torch.nn.Linear(32, 64), torch.nn.GELU(), torch.nn.Dropout(.20),
        torch.nn.Linear(64, 32), torch.nn.GELU(), torch.nn.Dropout(.10),
        torch.nn.Linear(32, 7))


def train_one(x_fit, y_fit, x_val, y_val, seed):
    torch.manual_seed(seed)
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=.01)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    xf = torch.as_tensor(np.asarray(x_fit, dtype=np.float32))
    yf = torch.as_tensor(np.asarray(y_fit, dtype=np.float32))
    xv = torch.as_tensor(np.asarray(x_val, dtype=np.float32))
    yv = torch.as_tensor(np.asarray(y_val, dtype=np.float32))
    generator = torch.Generator(device='cpu').manual_seed(seed + 17)
    best_loss, best_epoch, best_state, stale = math.inf, 0, None, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = torch.randperm(len(xf), generator=generator)
        for start in range(0, len(order), 256):
            idx = order[start:start + 256]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xf[idx]), yf[idx])
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite MLP training loss')
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            value = float(loss_fn(model(xv), yv))
        if value < best_loss - 1e-6:
            best_loss, best_epoch, stale = value, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if stale >= PATIENCE:
            break
    if best_state is None:
        raise RuntimeError('No finite validation checkpoint')
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        pred = torch.sigmoid(model(xv)).numpy().astype(np.float64)
    return pred, {'best_epoch': best_epoch, 'best_validation_bce': best_loss,
                  'epochs_run': epoch}


def fit_predict(x_train, y_train, task_train, x_test, seed):
    fit, valid = train_test_split(np.arange(len(y_train)), test_size=.15,
        random_state=seed, stratify=np.asarray(task_train))
    _, receipt = train_one(x_train[fit], y_train[fit], x_train[valid],
                           y_train[valid], seed)
    # Refit at the epoch count fixed by the inner split, using all outer-train
    # examples. No OOF or calibration labels affect the epoch choice.
    epochs = receipt['best_epoch']
    torch.manual_seed(seed + 1)
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=.01)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    x = torch.as_tensor(np.asarray(x_train, dtype=np.float32))
    y = torch.as_tensor(np.asarray(y_train, dtype=np.float32))
    generator = torch.Generator(device='cpu').manual_seed(seed + 31)
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(x), generator=generator)
        for start in range(0, len(order), 256):
            idx = order[start:start + 256]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x[idx]), y[idx])
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.inference_mode():
        pred = torch.sigmoid(model(torch.as_tensor(np.asarray(x_test, dtype=np.float32))))
    receipt['refit_epochs'] = epochs
    return pred.numpy().astype(np.float64), receipt


def route_metrics(y, cost, choice, overhead):
    idx = np.arange(len(y)); choice = np.asarray(choice, dtype=int)
    total = float(cost[idx, choice].sum() + overhead * len(y))
    baseline = float(cost[:, 0].sum())
    return {'records': int(len(y)), 'correct': int(y[idx, choice].sum()),
        'accuracy': float(y[idx, choice].mean()),
        'delta_correct_vs_k12': int((y[idx, choice] - y[:, 0]).sum()),
        'delta_pp_vs_k12': float(100 * (y[idx, choice] - y[:, 0]).mean()),
        'mean_k': float(KS[choice].mean()),
        'route_counts': {str(k): int((KS[choice] == k).sum()) for k in KS},
        'cost_proxy_seconds': total, 'baseline_proxy_seconds': baseline,
        'proxy_saving_fraction': float(1 - total / baseline),
        'assumed_router_seconds_per_question': float(overhead)}


def choose_policy(scores, y, cost):
    work = (40 - KS) / 28.
    curve = []
    for lam in LAMBDAS:
        choice = (scores - lam * work[None, :]).argmax(1)
        curve.append({'lambda': lam, **route_metrics(y, cost, choice, OVERHEAD)})
    eligible = [r for r in curve if r['delta_correct_vs_k12'] >= -int(np.floor(.01 * len(y)))
                and r['proxy_saving_fraction'] >= .01]
    if eligible:
        best = min(eligible, key=lambda r: (r['cost_proxy_seconds'], r['lambda']))
        return {'kind': 'mlp_policy', 'lambda': best['lambda']}, best, curve
    return {'kind': 'static_fallback_k12'}, route_metrics(y, cost,
        np.zeros(len(y), dtype=int), 0.), curve


def choose(scores, policy):
    if policy['kind'] == 'static_fallback_k12':
        return np.zeros(len(scores), dtype=int)
    work = (40 - KS) / 28.
    return (scores - policy['lambda'] * work[None, :]).argmax(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True, type=Path)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) > 2:
        raise RuntimeError(f'CPU-only probe must be limited to <=2 cores, got {cpus}')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)

    paths = [Path(__file__), ROOT / 'tools/route5_direct_pair_router_v1.py',
        FEATURE_RUN / 'private_pooled_features.npy', FEATURE_RUN / 'feature_receipt.json',
        FEATURE_RUN / 'private_six_pair_pca32_predictions.json',
        LABEL_RUN / 'private_labels.jsonl', LABEL_RUN / 'verification.json',
        LABEL_RUN / 'bank.json', LINEAR_RUN / 'summary.json']
    hashes = {str(p): digest(p) for p in paths}
    feature_receipt = read_json(FEATURE_RUN / 'feature_receipt.json')
    label_verification = read_json(LABEL_RUN / 'verification.json')
    if not feature_receipt['passed'] or not feature_receipt['all_prompt_tokens_used']:
        raise RuntimeError('Full-prompt pooled feature receipt failed')
    if not label_verification['passed']:
        raise RuntimeError('Stage41 labels are not verified')
    if digest(LABEL_RUN / 'private_labels.jsonl') != label_verification['labels_sha256']:
        raise RuntimeError('Stage41 label digest mismatch')
    bank = read_json(LABEL_RUN / 'bank.json')
    if [r['k'] for r in bank['routes']] != KS.tolist():
        raise RuntimeError('Wrong seven-route bank')
    features = np.load(FEATURE_RUN / 'private_pooled_features.npy', mmap_mode='r')
    if list(features.shape) != feature_receipt['shape'] or features.shape != (7680, 15361):
        raise RuntimeError('Unexpected pooled feature matrix')
    rows = read_jsonl(LABEL_RUN / 'private_labels.jsonl')
    if len(rows) != 7680:
        raise RuntimeError('Unexpected Stage41 label count')
    feature_ids = read_json(FEATURE_RUN / 'private_six_pair_pca32_predictions.json')
    ids = feature_ids['train_ids'] + feature_ids['calibration_ids']
    if ids != [r['global_id'] for r in rows]:
        raise RuntimeError('Feature and route labels are misaligned')
    if [r['split'] for r in rows[:6144]] != ['train'] * 6144:
        raise RuntimeError('Unexpected train partition')
    if [r['split'] for r in rows[6144:]] != ['calibration'] * 1536:
        raise RuntimeError('Unexpected calibration partition')
    task_names = sorted({r['task'] for r in rows})
    task_ids = {name: i for i, name in enumerate(task_names)}
    tasks = np.array([task_ids[r['task']] for r in rows], dtype=np.int64)
    y = np.array([r['correct'] for r in rows], dtype=np.float32)
    cost = np.array([r['cost_seconds'] for r in rows], dtype=np.float64)
    if y.shape != (7680, 7) or not np.isin(y, [0., 1.]).all():
        raise RuntimeError('Invalid correctness targets')
    if cost.shape != y.shape or not np.isfinite(cost).all() or (cost <= 0).any():
        raise RuntimeError('Invalid route costs')

    start_time = time.time()
    train_idx = np.arange(6144)
    oof = np.zeros((6144, 7), dtype=np.float64)
    fold_receipts = []
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    for fold, (fit_idx, valid_idx) in enumerate(folds.split(train_idx, tasks[:6144])):
        rep = representation(features[fit_idx], SEED + fold, components=32)
        x_fit = transform(features[fit_idx], rep).astype(np.float32)
        x_valid = transform(features[valid_idx], rep).astype(np.float32)
        pred, receipt = fit_predict(x_fit, y[fit_idx], tasks[fit_idx], x_valid,
                                    SEED + 100 + fold)
        oof[valid_idx] = pred
        receipt.update({'fold': fold, 'fit_records': int(len(fit_idx)),
                        'oof_records': int(len(valid_idx))})
        fold_receipts.append(receipt)
        del rep, x_fit, x_valid, pred
        gc.collect()
        print(json.dumps({'event': 'stage42_outer_fold_complete', **receipt}), flush=True)

    policy, selected, curve = choose_policy(oof, y[:6144], cost[:6144])
    # Freeze all choices before fitting against the complete training partition.
    write_json(out / 'frozen_policy.json', {'policy': policy,
        'selected_oof': selected, 'oof_curve': curve,
        'actions': KS.tolist(), 'lambda_grid': list(LAMBDAS),
        'selection_rule': 'TRAIN OOF: <=1pp accuracy loss, >=1% proxy saving including 0.9ms assumed router cost.'})

    rep = representation(features[:6144], SEED, components=32)
    x_train = transform(features[:6144], rep).astype(np.float32)
    x_cal = transform(features[6144:], rep).astype(np.float32)
    calpred, final_receipt = fit_predict(x_train, y[:6144], tasks[:6144], x_cal, SEED + 900)
    cal_choice = choose(calpred, policy)
    cal_metrics = route_metrics(y[6144:], cost[6144:], cal_choice,
        OVERHEAD if policy['kind'] == 'mlp_policy' else 0.)
    cal_pass = (policy['kind'] == 'mlp_policy'
        and cal_metrics['delta_correct_vs_k12'] >= -int(np.floor(.01 * 1536))
        and cal_metrics['proxy_saving_fraction'] >= .01)

    linear = read_json(LINEAR_RUN / 'summary.json')
    linear_cal = linear['arms']['fine7']['calibration']
    summary = {'passed': True, 'stage': 42,
        'method': 'shared 32-64-32-7 MLP predicting per-route correctness',
        'policy': policy, 'oof_selected': selected, 'calibration': cal_metrics,
        'passes_locked_calibration_gate': bool(cal_pass),
        'linear_stage41_calibration': linear_cal,
        'fold_receipts': fold_receipts, 'final_fit_receipt': final_receipt,
        'runtime_seconds': time.time() - start_time, 'cpu_ids': cpus,
        'source_input_sha256': hashes,
        'feature_scope': 'Stage38 verified full-prompt pooled embedding statistics; all prompt tokens used.',
        'evaluation_scope': '6144 train / OOF plus previously consumed 1536-question development calibration; no new independent benchmark.',
        'holdout_parsed_or_scored': False,
        'limitations': ['MLP accuracy heads share a representation across K actions; they do not establish generalization.',
            'Costs are resident likelihood-score proxies plus the fixed 0.9ms routing assumption; no new GPU throughput was measured.',
            'Calibration data were used by earlier stages and are not an untouched test set.']}
    write_json(out / 'summary.json', summary)
    write_json(out / 'verification.json', {'passed': True, 'source_and_input_hashes_preserved': all(
        digest(p) == d for p, d in hashes.items()), 'feature_label_identity_verified': True,
        'full_prompt_features': True, 'fold_local_pca': True,
        'policy_frozen_before_calibration': True, 'holdout_parsed_or_scored': False,
        'cpu_ids': cpus, 'cuda_initialized': bool(torch.cuda.is_initialized())})
    # A compact report contains aggregate scores only; per-question predictions,
    # prompts and trained parameters are never written.
    report = [
        '# Stage42：共享非线性路由器容量诊断', '',
        '用共享 MLP 同时预测七个 K 档位的正确性，检查 Stage41 失败是否来自线性模型容量不足。输入为 Stage38 验证过的完整提示词池化特征；PCA 仅在每个训练折拟合。模型和成本系数只由训练 OOF 选择，随后在既有开发校准集锁定复核。', '',
        '| 方法 | OOF 策略 | OOF 准确率差 | OOF 代理节省 | 校准准确率差 | 校准代理节省 | 平均 K | 通过校准门槛 |',
        '|---|---|---:|---:|---:|---:|---:|---|',
        f"| 共享 MLP | {policy['kind']} | {selected['delta_pp_vs_k12']:+.3f} pp | {selected['proxy_saving_fraction']*100:.2f}% | {cal_metrics['delta_pp_vs_k12']:+.3f} pp | {cal_metrics['proxy_saving_fraction']*100:.2f}% | {cal_metrics['mean_k']:.2f} | {'是' if cal_pass else '否'} |",
        f"| Stage41 线性对照 | {linear['arms']['fine7']['policy']['kind']} | {linear['arms']['fine7']['oof']['delta_pp']:+.3f} pp | {linear['arms']['fine7']['oof']['proxy_saving_fraction']*100:.2f}% | {linear_cal['delta_pp']:+.3f} pp | {linear_cal['proxy_saving_fraction']*100:.2f}% | {linear_cal['mean_k']:.2f} | 否 |", '',
        '校准集已经用于此前开发，不能视作独立测试。代理成本不是新测得的 GPU 吞吐。未读取留出集、未写出逐题预测或模型权重。', '',
        '运行目录：`runs/stage42_shared_mlp_20261216_01`；程序：`tools/train_route5_shared_mlp_stage42_v1.py`。',
    ]
    (ROOT / 'analysis/STAGE42_SHARED_MLP_RESULTS_20261216.zh-CN.md').write_text('\n'.join(report) + '\n')
    print(json.dumps({'event': 'stage42_complete', 'passes_locked_calibration_gate': cal_pass,
        'oof': selected, 'calibration': cal_metrics}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
