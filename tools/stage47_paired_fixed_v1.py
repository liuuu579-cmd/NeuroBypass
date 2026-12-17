"""Paired K20 comparisons on the fixed Stage47 shard and historical Stage29 tasks."""
import os
import json
import numpy as np
from stage47_complete_bank_v1 import (ROOT, OLD, HIST, SEEDS, TASKS, WIKI, read, write,
                                      require, metric_value, score_fields, sha256)
from stage47_bank_report_v1 import verify

RUN = ROOT / 'runs/stage47_bank_20261217_02_main'
OUTPUT = ROOT / 'analysis/stage47_paired_fixed_20261217.json'
EVO = 'evopress_whole_opt'
METHODS = ('dynamic', 'static256', 'static800', 'evo64')
DRAWS = 5000
SEED = 470581


def outcome(record, scores):
    return metric_value(dict(task=record['task'], **score_fields(record, scores)))


def replay_evo(records):
    protocol = read(OLD / 'protocol.json')
    require(protocol['search']['generations'] == 64 and protocol['search_seeds'] == SEEDS, 'search')
    masks = {p['seed']: sorted(p['skips']) for p in read(OLD / 'policies_002.json')
             if p['name'] == EVO and p['k'] == 20}
    require(sorted(masks) == SEEDS, 'EvoPress seeds')
    positions = {(r['task'], r['sample']): i for i, r in enumerate(records)}
    values = np.full((len(records), len(SEEDS)), np.nan)
    with HIST.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row['policy'] != EVO:
                continue
            i = positions[row['task'], row['sample']]
            j = SEEDS.index(row['seed'])
            r = records[i]
            require(np.isnan(values[i, j]) and row['k'] == 20 and row['skips'] == masks[row['seed']]
                    and r['document_sha256'] == row['document_sha256']
                    and row['target_tokens'] == sum(r['target_lengths'])
                    and len(row['scores']) == len(r['sequence_ids'])
                    and np.isfinite(row['scores']).all(), 'EvoPress identity')
            values[i, j] = outcome(r, row['scores'])
            require(values[i, j] == metric_value(row), 'EvoPress primary metric')
    require(np.isfinite(values).all(), 'incomplete EvoPress')
    return values


def paired_draws(numerators, weights, groups, rng):
    """Resample questions or articles with all methods and seeds kept together."""
    _, cluster = np.unique(groups, return_inverse=True)
    cluster = cluster.reshape(-1)
    n = int(cluster.max()) + 1
    totals = np.zeros((n, len(METHODS) + 1))
    np.add.at(totals, cluster, np.column_stack((numerators, weights)))
    boot = np.empty((DRAWS, len(METHODS)))
    for start in range(0, DRAWS, 32):
        target = boot[start:start + 32]
        ids = rng.integers(n, size=(len(target), n)) + np.arange(len(target))[:, None] * n
        counts = np.bincount(ids.ravel(), minlength=len(target)*n).reshape(len(target), n)
        sample = counts @ totals
        target[:] = sample[:, :-1] / sample[:, -1:]
    return numerators.sum(axis=0) / weights.sum(), boot


def intervals(observed, draws, wiki=False):
    def stat(value, samples):
        return {'value': float(value), 'ci95': np.quantile(samples, [.025, .975]).tolist()}
    method_scores = {}
    contrasts = {}
    for j, name in enumerate(METHODS):
        item = stat(observed[j], draws[:, j])
        if wiki:
            item['ppl'] = stat(np.exp(observed[j]), np.exp(draws[:, j]))
        method_scores[name] = item
        for k in range(j + 1, len(METHODS)):
            factor = -1 if wiki else 100
            contrasts[name + '_vs_' + METHODS[k]] = stat(
                factor * (observed[j] - observed[k]), factor * (draws[:, j] - draws[:, k]))
    return {'metric': 'nll_per_token' if wiki else 'accuracy',
            'contrast_unit': 'nll_per_token' if wiki else 'percentage_points',
            'methods': method_scores, 'contrasts': contrasts}


def paired_counts(methods):
    baseline = methods['static256']
    out = {}
    for name, values in methods.items():
        if name == 'static256':
            continue
        change = values - baseline
        rescues = (change > 0).sum(axis=0)
        losses = (change < 0).sum(axis=0)
        require(np.array_equal(rescues - losses, change.sum(axis=0)), 'paired counts')
        out[name] = {'rescued_by_seed': rescues.tolist(), 'lost_by_seed': losses.tolist(),
                     'mean_rescued': float(rescues.mean()), 'mean_lost': float(losses.mean())}
    return out


def main():
    affinity = sorted(os.sched_getaffinity(0))
    require(set(affinity) <= {30, 31}, 'use reserved cores')
    records, known, choices, indices, hashes = verify(RUN, 'fixed')
    require(indices == list(range(len(records))), 'population')
    fixed = read(RUN / 'fixed_summary.json')
    require(hashes == fixed['private_shard_sha256'], 'fixed shard provenance')
    old = { (r['task'], r['seed']): r for r in read(OLD/'summary.json')['quality']
            if r['k'] == 20 and r['policy'] == EVO }
    evo = replay_evo(records)
    rng = np.random.default_rng(SEED)
    tasks, mc, resamples = {}, [], []
    for task in TASKS:
        ids = [i for i in indices if records[i]['task'] == task]
        wiki = task == WIKI
        weights = np.array([sum(records[i]['target_lengths']) if wiki else 1 for i in ids])
        groups = [records[i]['document'] if wiki else i for i in ids]
        methods = {
            'dynamic': np.array([[outcome(records[i], known[i][a]) for a in choices[i]] for i in ids]),
            'static256': np.array([[outcome(records[i], known[i][0])] for i in ids]),
            'static800': np.array([[outcome(records[i], known[i][1])] for i in ids]),
            'evo64': evo[ids],
        }
        matrix = np.column_stack([methods[m].mean(axis=1) for m in METHODS])
        point, draws = paired_draws(matrix, weights, groups, rng)
        field = 'nll_per_token' if wiki else ('accuracy' if task == 'winogrande' else 'accuracy_norm')
        for j, s in enumerate(SEEDS):
            require(abs(evo[ids, j].sum()/weights.sum() - old[task, s][field]) < 1e-9,
                    'historical reproduction')
        for j, m in enumerate(METHODS[:3]):
            require(abs(point[j] - fixed['tasks'][task][m]) < 1e-9, 'fixed reproduction')
        item = intervals(point, draws, wiki)
        item.update(records=len(ids), clusters=len(set(groups)))
        if wiki:
            item['scored_tokens'] = int(weights.sum())
            for m, x in methods.items():
                item['methods'][m]['stage29_mean_seed_ppl'] = float(np.exp(x.sum(0)/weights.sum()).mean())
        else:
            item['vs_static256'] = paired_counts(methods)
            mc.append(point)
            resamples.append(draws)
        tasks[task] = item
    macro = intervals(np.mean(mc, axis=0), np.mean(resamples, axis=0))
    provenance = [ROOT/'tools'/name for name in ('stage47_complete_bank_v1.py',
                  'stage47_bank_report_v1.py', 'stage47_paired_fixed_v1.py')]
    provenance.extend([HIST, OLD/'policies_002.json', OLD/'summary.json', OLD/'protocol.json',
                       RUN/'protocol.json', RUN/'fixed_summary.json'])
    require(sha256(HIST) == read(OLD/'evidence_hashes.json')[HIST.name]['sha256'], 'history drift')
    result = {
        'stage': 47, 'phase': 'fixed', 'records': len(indices), 'tasks': tasks, 'macro_mc': macro,
        'seeds': SEEDS, 'cpu_ids': affinity, 'bootstrap_draws': DRAWS, 'rng_seed': SEED,
        'scope': 'OPT-13B K20. Historical populations and frozen checkpoints. No fitting or timing. '
                 'EvoPress is the Stage29 whole-layer 64-generation adaptation.',
        'metrics': 'Accuracy fractions (length-normalized except WinoGrande). Equal-weight MC task macro. '
                   'Wiki PPL exponentiates mean seed token-weighted NLL. Original mean seed PPL also given.',
        'paired': 'Positive contrasts favor first method. Paired percentile intervals resample questions '
                  'within task or whole Wiki articles, holding seeds fixed. Unadjusted for multiple tests. '
                  'Rescues and losses compare to route 0 by seed, with a singleton for static800.',
        'private_shard_sha256': hashes, 'sha256': {str(p.relative_to(ROOT)): sha256(p) for p in provenance}}
    json.dumps(result, allow_nan=False)
    write(OUTPUT, result)
    for name, item in [*tasks.items(), ('macro', macro)]:
        print(name, json.dumps({'comparisons': item['contrasts'],
                                'dynamic_vs_static256_counts': item.get('vs_static256', {}).get('dynamic')}))


if __name__ == '__main__':
    main()
