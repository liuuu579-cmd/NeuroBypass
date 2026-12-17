"""Exploratory, matched OPT-13B comparison, three pruning ratios on the same documents."""
from stage54_opt_scores_v1 import (ROOT, S53, KS, NEW, BANKS, DRAWS, REPS, prompts, banks,
                                   read, write, require, sha256, Path, torch, np, json)
from stage54_opt_fit_v1 import provenance, controls, DATA, SEEDS
from stage50_eval_v1 import DIRS
import hashlib
import sys


BOOT = 5000
SEED = 540581
LENGTHS = [64, 128, 256, 512]
LABELS = ['kl', 'nll']


def collect(folder, fits):
    rows, ids = prompts()
    cfg = read(folder / 'protocol.json')
    done = read(folder / 'done.json')
    require(cfg['seed'] == DRAWS and cfg['per_length'] == REPS
            and cfg['sample_hash'] == hashlib.sha256(np.asarray(ids, dtype='<i4').tobytes()).hexdigest()
            and len(done['workers']) == 3 and done['preserved'] and done['passed'], 'collection')
    for key, h in cfg['inputs'].items():
        if key.startswith(('tools/', 'runs/')):
            require(sha256(ROOT / key) == h, 'source integrity')
    raw = {}
    for rank, record in enumerate(done['workers']):
        path = folder / f'private_eval_{rank}.jsonl'
        require(record == read(folder / f'worker_{rank}.json') and record['passed']
                and record['evaluation'] == sha256(path) and record['max_error'] < 1e-6, 'scores')
        for i, (sample, values) in zip(ids[rank::3], map(json.loads, path.open()), strict=True):
            require(i == sample and i not in raw, 'id')
            raw[i] = values
    require(len(raw) == len(ids), 'coverage')
    prior = list(map(json.loads, (S53 / 'private_scores.jsonl').open()))
    before = read(S53 / 'protocol.json')
    require(read(S53 / 'status.json')['exit_code'] == 0 and before['verified'] == 8, 'old scores')
    for f in [DATA / 'distill.json', DIRS['trio'] / 'fit.json', ROOT / 'tools/stage50_fit_v1.py']:
        require(before['hashes'][str(f)] == sha256(f), 'original distillation')
    for i in ids:
        require(all(prior[i][key] == rows[i][key] for key in (
            'sample', 'prompt_length', 'prompt_sha256', 'extended_sequence_sha256')), 'old id')
        raw[i]['20'] = [np.array(prior[i][name]).mean(0).tolist() for name in LABELS]
    lengths = np.array([rows[i]['prompt_length'] for i in ids])
    info = {}
    for k in KS:
        fixed = controls(folder, k)
        default = fixed['best_route']
        checkpoints = provenance(k)
        zero = []
        for seed, rec in zip(SEEDS, checkpoints):
            ck = torch.load(rec['path'], map_location='cpu', weights_only=True)
            require(ck['seed'] == seed and ck['observe'] and ck['bank_sha256'] == sha256(BANKS[k]), 'teacher')
            state = ck['state_dict']
            if (state['prior'][1:] > 0).all() and all(torch.count_nonzero(state['head.1.'+p]) == 0
                                                     for p in ('weight', 'bias')):
                zero.append(seed)
        fit_dir = fits[k] if k in NEW else DIRS['trio']
        fit = read(fit_dir / 'fit.json')
        require(read(fit_dir / 'status.json')['exit_code'] == 0 and fit['models'] == 3 and
                fit['width'] == 16 and fit['train'] == 32768 and fit['dev'] == 2048 and
                fit['checkpoint_sha256'] == sha256(fit_dir / 'private_compact.pt') and
                fit['teacher_meta_sha256'] == sha256(DATA / 'distill.json'), 'student')
        if k in NEW:
            src = fit_dir / 'private_routes.jsonl'
            require(fit['k'] == k and fit['teachers'] == checkpoints and fit['control'] == fixed and
                    fit['decisions_sha256'] == sha256(src) and
                    fit['script_sha256'] == sha256(ROOT / 'tools/stage54_opt_fit_v1.py'), 'new routes')
            routes = list(map(json.loads, src.open()))
        else:
            require(fit['checkpoint_sha256'] == before['compact'][1], 'old student')
            routes = [prior[i] for i in ids]
        for i, decision in zip(ids, routes, strict=True):
            require(decision['sample'] == i and decision['prompt_sha256'] == rows[i]['prompt_sha256'], 'routes')
        policy = {}
        for field, label in [('choices', 'original'), ('votes', 'trio')]:
            votes = np.array([r[field] for r in routes])
            require(votes.shape == (len(ids), 3) and votes.min() >= 0 and votes.max() < 8, 'voters')
            policy[label] = np.where((votes == votes[:, :1]).all(1), votes[:, 0], default)
            for seed, v in zip(SEEDS, votes.T):
                if field == 'choices' and seed in zero:
                    require((v == 0).all(), 'zero-prior voters')
                policy[f'{label}_{seed}'] = v
        if k == 20:
            require(np.array_equal(policy['trio'], [r['compact'][1] for r in routes]), 'K20 replay')
        scores = np.array([raw[i][str(k)] for i in ids])
        require(scores.shape == (len(ids), 2, 8) and np.isfinite(scores).all() and scores.min() > -1e-6, 'values')
        info[k] = (scores, policy, dict(fixed=fixed, checkpoint_sha256=fit['checkpoint_sha256'],
             student_epoch=fit['best']['epoch'], dev=fit['best'], n_params=fit['n_params'],
             teacher_epochs=[r['epoch'] for r in checkpoints], zero_voters=zero,
             teacher_sha256=[r['sha256'] for r in checkpoints], bank_sha256=sha256(BANKS[k]),
             fit_sha256=sha256(fit_dir / 'fit.json'), run=fit_dir.name))
    return info, lengths, dict(collect=folder.name, sampling_seed=DRAWS, sample_hash=cfg['sample_hash'],
           n_docs=len(ids), docs_per_length=REPS, bootstrap=BOOT, seed=SEED, lengths=LENGTHS,
           source_sha256={f.name: sha256(f) for f in [Path(__file__), ROOT / 'tools/stage54_opt_scores_v1.py',
                              ROOT / 'tools/stage54_opt_fit_v1.py', ROOT / 'tools/stage50_fit_v1.py']},
           collection_protocol_sha256=sha256(folder / 'protocol.json'), collection_done_sha256=sha256(folder / 'done.json'),
           stage53_done_sha256=sha256(S53 / 'done.json'), stage50_data_sha256=sha256(DATA / 'distill.json'),
           checks=sum(x['checks'] for x in done['workers']), max_error=max(x['max_error'] for x in done['workers']))


def stats(values):
    return {label: dict(estimate=float(a[0]), ci95=np.quantile(a[1:], [.025, .975]).tolist())
            for label, a in values.items()}


def stratum(x, routes, default, weights):
    values = {'fixed800': weights @ x[:, default], 'fixed256': weights @ x[:, 0],
              'oracle': weights @ x.min(1)}
    for label in ('trio', 'original'):
        t = routes[label]
        values[label] = weights @ x[np.arange(len(t)), t]
        mix = np.eye(8)[t]
        key = 'shuffle_' + label
        # Preserve observed path frequencies within each bootstrap sample.
        values[key] = ((weights @ x) * (weights @ mix)).sum(1)
        require(np.isclose(values[key][0], x[:, t].mean(), atol=1e-12, rtol=0), 'shuffle')
        if len(set(t)) == 1:
            values[key] = values[label]
        values['matching_' + label] = values[key] - values[label]
        values['vs800_' + label] = values['fixed800'] - values[label]
        values['vs256_' + label] = values['fixed256'] - values[label]
    values['vs_original'] = values['original'] - values['trio']
    values['oracle_gap'] = values['fixed800'] - values['oracle']
    return values


def analyze(info, lengths):
    masks = banks()
    report = {}
    for k in KS:
        scores, policy, meta = info[k]
        default = meta['fixed']['best_route']
        rng = np.random.default_rng(SEED)
        by_length = {label: {} for label in LABELS}
        for p in LENGTHS:
            take = lengths == p
            require(take.sum() == REPS, 'stratum')
            weights = np.vstack([np.ones(REPS), rng.multinomial(REPS, np.full(REPS, 1/REPS), size=BOOT)]) / REPS
            routes = {key: v[take] for key, v in policy.items()}
            for col, label in enumerate(LABELS):
                by_length[label][p] = stratum(scores[take, col, :], routes, default, weights)
        metrics = {}
        for col, label in enumerate(LABELS):
            data = by_length[label]
            avg = {key: np.mean([data[p][key] for p in LENGTHS], axis=0) for key in data[LENGTHS[0]]}
            metrics[label] = dict(average=stats(avg), by_length={p: stats(d) for p, d in data.items()},
                                  path_means=scores[:, col, :].mean(0).tolist())
            for which in ['trio', 'original']:
                alternative = [x[default] - x[t] for x, t in zip(scores[:, col, :], policy[which])]
                require(abs(sum(alternative)/len(lengths) - avg['vs800_'+which][0]) < 1e-10, 'paired mean')
        diag = {}
        for name, t in policy.items():
            original = policy['original']
            count = int((t != default).sum())
            denominator = count + int((original != default).sum())
            hits = int(((t != default) & (t == original)).sum())
            used = sorted(set.union(*[set(range(40)) - set(masks[k][i]) for i in set(t)]))
            diag[name] = dict(histogram=np.bincount(t, minlength=8).tolist(), switches=count,
                agreement=float((t == original).mean()), switch_f1=2*hits/denominator if denominator else None,
                layer_union=used, **{key: float(scores[np.arange(len(t)), col, t].mean())
                                    for col, key in enumerate(LABELS)})
        report[k] = dict(metadata=meta, policies=diag, metrics=metrics)
    return report


if __name__ == '__main__':
    folder, a, b, target = map(Path, sys.argv[1:])
    info, lengths, meta = collect(folder, {16: a, 24: b})
    results = analyze(info, lengths)
    write(target, dict(protocol=meta, results=results))
    for k, entry in results.items():
        print(k, entry['policies']['trio'])
        for label in LABELS:
            v = entry['metrics'][label]['average']
            print(label, {key: v[key] for key in ['matching_trio', 'vs800_trio', 'vs_original', 'oracle_gap']})
