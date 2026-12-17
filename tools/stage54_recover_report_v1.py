"""Audit the Stage54 paired recovery pilot and estimate conditional uncertainty."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
from collections import Counter
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARMS = ('static', 'trio')
METRICS = ('kl', 'nll', 'token_acc')
STATES = ('before', 'after')
B = 5000
SEED = 540579


def read(path):
    return json.loads(path.read_text())


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(run):
    done = read(run/'done.json')
    cfg = read(run/'protocol.json')
    require(read(run/'status.json')['exit_code'] == 0 and cfg['script'] == digest(ROOT/'tools/stage54_recover_v1.py'), 'run')
    require(all(done[name] == digest(run/f'{name}.json') for name in ('protocol', *ARMS)), 'receipts')
    require(len(set(cfg['train'])) == 800 and len(set(cfg['test'])) == 256, 'split sizes')
    meta = dict(script_sha256=cfg['script'], training_seed=cfg['seed'], protocol_sha256=done['protocol'],
                n_train=800, n_test=256, targets_train=32, targets_test=128, optimizer_steps=100,
                batch=8, lora_rank=8, lora_alpha=16, adapter_params=3276800, arm={})
    frozen = ROOT/'runs/stage53_frozen_20261217_01/private_scores.jsonl'
    require(digest(frozen) == cfg['stage53']['scores'], 'reference')
    refs = {r['sample']:r for r in map(json.loads, frozen.open())}
    result = {}
    for arm in ARMS:
        receipt = read(run/f'{arm}.json')
        path = run/f'private_eval_{arm}.json'
        require(digest(path) == receipt['scores'] and digest(run/f'private_{arm}.pt') == receipt['weights'], 'hash')
        history = read(run/f'private_train_{arm}.json')
        require(len(history) == 100 and all(x['step'] == k+1 and np.isfinite([x['norm'],x['loss']]).all()
                for k,x in enumerate(history)) and sum(x['retries'] for x in history) == receipt['retries'], 'updates')
        rows = read(path)
        require([r['sample'] for r in rows] == cfg['test'], 'ordered ids')
        require(sum(receipt['train_routes'].values()) == 800, 'train coverage')
        for row in rows:
            ref = refs[row['sample']]
            k = ref['compact'][1] if arm == 'trio' else 1
            require(k == row['route'] and ref['prompt_length'] == row['prompt'], 'route')
            for m in ('kl','nll'):
                require(np.max(np.abs(np.array(ref[m])[:,k]-row['before'][m])) < 1e-5, 'replay')
        meta['arm'][arm] = {k:receipt[k] for k in ('weights','scores','retries','max_error','train_routes')}
        meta['arm'][arm]['test_routes'] = dict(Counter(r['route'] for r in rows))
        result[arm] = rows
    return result, meta


def summarize(rows):
    lengths = np.asarray([r['prompt'] for r in rows['static']])
    groups = [np.flatnonzero(lengths == p) for p in [64,128,256,512]]
    require(all(len(g) == 64 for g in groups), 'balanced lengths')
    rng = np.random.default_rng(SEED)
    draws = np.concatenate([rng.choice(g, size=(B,len(g))) for g in groups], axis=1)

    def estimate(x):
        ci = np.percentile(x[draws].mean(1), [2.5,97.5])
        return dict(mean=float(x.mean()), ci95=ci.tolist())

    out = {}
    for metric in METRICS:
        x = {f'{a}_{s}':np.array([r[s][metric] for r in rows[a]]).mean(axis=1)
             for a in ARMS for s in STATES}
        require(all(np.isfinite(v).all() for v in x.values()), 'nonfinite')
        sign = 1 if metric == 'token_acc' else -1
        stats = {k:float(v.mean()) for k,v in x.items()}
        gain = {a:sign*(x[f'{a}_after']-x[f'{a}_before']) for a in ARMS}
        for a in ARMS:
            stats[f'{a}_recovery'] = estimate(gain[a])
        for s in STATES:
            stats[f'trio_advantage_{s}'] = estimate(sign*(x[f'trio_{s}']-x[f'static_{s}']))
        stats['extra_recovery_trio'] = estimate(gain['trio']-gain['static'])
        out[metric] = stats
    return out


if __name__ == '__main__':
    rows, metadata = audit(Path(sys.argv[1]))
    out = dict(pilot=metadata, paired_bootstrap=dict(seed=SEED, resamples=B,
               unit='document within length', positive='recovery or advantage of trio'),
               metrics=summarize(rows))
    with Path(sys.argv[2]).open('x') as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(out, indent=2))
