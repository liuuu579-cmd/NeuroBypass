"""Paired diagnostics for a frozen K20 bank. All outputs are aggregate statistics.

Rows are questions or Wiki conditional windows. Each row has eight measured
outcomes and three independent frozen router choices. The estimand averages
model seeds on the same rows. No model voting or checkpoint selection occurs.
"""
from collections import defaultdict
import math

import numpy as np


BOOTSTRAPS = 5000
PERMUTATIONS = 9999
RNG_SEED = 470579


def _intervals(scores, route_mass, routed, weights, cluster, scale, rng):
    """Paired cluster bootstrap, re-estimating route frequencies on each draw."""
    n_groups = int(cluster.max()) + 1
    # Eight outcome sums, eight marginal counts, dynamic sum, denominator,
    # row count. Frequencies weight requests even when the metric weights tokens.
    sufficient = np.column_stack((scores, route_mass, routed, weights, np.ones(len(scores))))
    totals = np.zeros((n_groups, sufficient.shape[1]))
    np.add.at(totals, cluster, sufficient)
    samples = np.empty((BOOTSTRAPS, 3))
    for begin in range(0, BOOTSTRAPS, 32):
        batch = samples[begin:begin + 32]
        # Convert resampled group indices to multiplicities to limit peak RAM.
        draws = rng.integers(n_groups, size=(len(batch), n_groups))
        draws += np.arange(len(batch))[:, None] * n_groups
        counts = np.bincount(draws.ravel(), minlength=len(batch) * n_groups)
        resampled = np.einsum('ij,jk->ik', counts.reshape(len(batch), n_groups), totals)
        outcome, freq = resampled[:, :8], resampled[:, 8:16] / resampled[:, 18:19]
        expected = (outcome * freq).sum(axis=1)
        controls = np.column_stack((outcome[:, 0], outcome[:, 1], expected))
        batch[:] = scale * (resampled[:, 16:17] - controls) / resampled[:, 17:18]
    return np.quantile(samples, [.025, .975], axis=0).T.tolist()


def _shuffle_test(scores, choices, denominator, scale, rng, blocks=None):
    """Shuffle whole rows of choices jointly across seeds. Count ties in the tail."""
    n = len(scores)
    rows = np.arange(n)
    # Preserve the dependence among seeds. Identical route triples have identical
    # contributions for any given destination row.
    triples, assignment = np.unique(choices, axis=0, return_inverse=True)
    assignment = assignment.reshape(-1)
    payoff = sum(scores[:, c] for c in triples.T) / choices.shape[1]
    observed = payoff[rows, assignment].sum()
    direction = np.sign(scale)
    tolerance = 1e-12 * max(1., abs(observed))
    movable = n if blocks is None else sum(block.size for block in blocks)
    source = rows.copy()
    tail = 0
    total = 0.
    for _ in range(PERMUTATIONS):
        if blocks is None:
            order = rng.permutation(assignment)
        else:
            for block in blocks:
                source[block] = rng.permutation(block, axis=0)
            order = assignment[source]
        result = payoff[rows, order].sum()
        tail += int(direction * (result - observed) >= -tolerance)
        total += result
    return {'p_one_sided': (1 + tail) / (1 + PERMUTATIONS), 'repeats': PERMUTATIONS,
            'at_least_as_good': tail, 'movable_rows': movable,
            'null_mean': float(total / (denominator * PERMUTATIONS)),
            'joint_across_seeds': True, 'unit': 'row' if blocks is None else 'equal-size articles'}


def _article_blocks(cluster):
    """Within each article size, exchange complete route sequences in row order."""
    members = defaultdict(list)
    for i, key in enumerate(cluster):
        members[key].append(i)
    strata = defaultdict(list)
    for indices in members.values():
        strata[len(indices)].append(indices)
    return [np.asarray(group) for group in strata.values() if len(group) > 1]


def analyze(task, scores, choices, groups, tokens):
    """Return JSON-safe metrics for one task. Positive deltas favor the router.

    scores[n,8] holds binary correctness or Wiki window NLL sums. choices[n,3]
    consists of zero-based indices. groups[n] identifies questions or articles,
    tokens[n] is the number of scored tokens, used only for Wiki. Preserve window
    order within each article for the block permutation sensitivity check.
    """
    wiki = task == 'wikitext_conditional'
    scores = np.asarray(scores, dtype=np.float64)
    choices = np.asarray(choices)
    groups = np.asarray(groups)
    n = len(scores)
    if not n or scores.shape != (n, 8) or not np.isfinite(scores).all():
        raise ValueError('Expected a finite, nonempty N by 8 outcome matrix')
    if choices.shape != (n, 3) or choices.dtype.kind not in 'iu' or (choices < 0).any() or (choices >= 8).any():
        raise ValueError('Expected three integer action indices per input in [0,7]')
    if groups.shape != (n,) or any(g is None or g != g for g in groups):
        raise ValueError('Expected one cluster id per input')
    cluster = np.unique(groups, return_inverse=True)[1].reshape(-1)
    n_groups = int(cluster.max()) + 1
    if not wiki and (n_groups != n or not np.isin(scores, [0., 1.]).all()):
        raise ValueError('Multiple choice rows require unique question ids and binary correctness')
    weights = np.asarray(tokens, dtype=np.float64) if wiki else np.ones(n)
    if weights.shape != (n,) or not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError('Invalid scored-token counts')
    denominator = float(weights.sum())
    scale = -1. if wiki else 100.

    def report(value):
        ret = {'value': float(value)}
        if wiki:
            ret['ppl'] = math.exp(value)
        return ret

    # Uniform permutations have an exact expectation using marginal frequencies.
    # Frequencies are taken over examples, regardless of their token counts.
    marginal = np.stack([np.bincount(col.astype(np.int64), minlength=8) for col in choices.T])
    mass = np.eye(8)[choices].mean(axis=1)
    by_index = scores.sum(axis=0) / denominator
    selected = scores[np.arange(n)[:, None], choices]
    routed = selected.mean(axis=1)
    oracle = scores.min(axis=1) if wiki else scores.max(axis=1)
    metrics = {'dynamic': report(routed.sum() / denominator),
               'static256': report(by_index[0]), 'static800': report(by_index[1]),
               'uniform': report(by_index.mean()),
               'shuffled': report(np.dot(by_index, mass.mean(axis=0))),
               'oracle': report(oracle.sum() / denominator)}
    per_seed = []
    for j, counts in enumerate(marginal):
        dynamic = report(selected[:, j].sum() / denominator)
        shuffled = report(np.dot(by_index, counts / n))
        record = {'seed_index': j, 'counts': counts.tolist(), 'dynamic': dynamic,
                  'shuffled': shuffled, 'delta_vs_shuffled': scale * (dynamic['value'] - shuffled['value'])}
        if not wiki:
            for i, name in enumerate(('static256', 'static800')):
                diff = selected[:, j] - scores[:, i]
                record[name] = {'rescued': int((diff > 0).sum()), 'lost': int((diff < 0).sum())}
        per_seed.append(record)
    if wiki:
        metrics['dynamic']['mean_seed_ppl'] = float(np.mean([s['dynamic']['ppl'] for s in per_seed]))
    per_index = [dict(index=i, selected_count=int(marginal[:, i].sum()), **report(v))
                 for i, v in enumerate(by_index)]
    boot_rng, perm_rng, block_rng = [np.random.default_rng(seq)
                                    for seq in np.random.SeedSequence(RNG_SEED).spawn(3)]
    bounds = _intervals(scores, mass, routed, weights, cluster, scale, boot_rng)
    comparisons = {}
    for name, ci in zip(('static256', 'static800', 'shuffled'), bounds):
        delta = scale * (metrics['dynamic']['value'] - metrics[name]['value'])
        comparisons[name] = {'delta': delta, 'ci95': ci}
    permutation = _shuffle_test(scores, choices, denominator, scale, perm_rng)
    if wiki:
        permutation['article_block_sensitivity'] = _shuffle_test(
            scores, choices, denominator, scale, block_rng, _article_blocks(cluster))
        permutation['caveat'] = ('Individual windows in an article are dependent. The row-shuffle p is '
                                 'descriptive. Whole-article shuffles condition on equal window counts.')
    return {'task': str(task), 'records': n, 'clusters': n_groups,
            'metric': 'nll_per_token' if wiki else 'accuracy',
            'delta_unit': 'nll_per_token' if wiki else 'pp',
            'direction': 'Positive delta favors dynamic. Intervals and one-sided p are unadjusted.',
            'aggregation': ('Mean seed token-weighted NLL. ppl = exp(value), including for expected '
                            'shuffled NLL. mean_seed_ppl averages seed PPL as in Stage29.' if wiki
                            else 'Mean seed fraction correct. Deltas in percentage points.'),
            'metrics': metrics, 'per_seed': per_seed, 'per_index': per_index,
            'comparisons': comparisons, 'permutation': permutation,
            'bootstrap': {'repeats': BOOTSTRAPS, 'unit': 'article' if wiki else 'question',
                          'method': 'Paired percentile, route marginals recomputed in every draw, seeds fixed.'},
            'random_seed': RNG_SEED}
