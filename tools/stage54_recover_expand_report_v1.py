"""Paired C4 and multiple-choice comparison with a same-weights random-routing control."""
from stage54_recover_expand_v1 import (TEST, TRAIN, EV, ROOT, TASKS, mc_indices, np, read, write,
    Path, require, sha256, json, score_fields, metric_value)
from stage54_recover_report_v1 import audit
from stage47_bank_report_v1 import verify
from stage50_data_v1 import S47
from collections import Counter
import sys

B = 5000
SEED = 540581
LABELS = ['static_before','trio_before','static_after','trio_after','forced_static_trio_weights',
          'within_group_shuffle_after','within_group_shuffle_before']


def rows_for(run, phase, cfg, done):
    idx = list(range(4096)) if phase == 'c4' else cfg['mc_ids']
    rows = []
    for rank in [0,1]:
        name = f'{phase}_{rank}'
        rec = read(run/f'{name}.json')
        path = run/f'private_{name}.jsonl'
        require(sha256(path) == rec['scores'] and sha256(run/f'{name}.json') == done[name], 'receipt')
        part = list(map(json.loads,path.open()))
        require([r['i'] for r in part] == idx[rank::2] and len(part) == rec['count'], 'coverage')
        rows.extend(part)
    rows.sort(key=lambda r:r['i'])
    return rows


def evidence(phase, cfg, rows):
    if phase == 'c4':
        ref_file = TEST/'private_scores.jsonl'
        require(sha256(ref_file) == read(TRAIN/'protocol.json')['stage53']['scores'], 'C4 digest')
        c4 = list(map(json.loads,ref_file.open()))
    else:
        require(cfg['mc_ids'] == mc_indices() and cfg['decisions'] == sha256(EV/'private_decisions.npz'), 'MC ids')
        mc = np.load(EV/'private_decisions.npz', allow_pickle=False)['historical'][:,1]
        records, known, _, _, _ = verify(S47,'complete')
    for row in rows:
        i, label = row['i'], row['label']
        keys = list(map(str,cfg['paths'][label]))
        require(set(row['pre']) == {'1',str(row['route'])} and list(row['trio']) == keys, 'path coverage')
        if phase == 'c4':
            ref = c4[i]
            require(i == ref['sample'] and str(ref['prompt_length']) == label
                    and row['route'] == ref['compact'][1], 'C4 decision')
            expected = {k:[np.mean(np.array(ref[m])[:,int(k)]) for m in ('kl','nll')] for k in keys}
        else:
            rec = records[i]
            require(rec['task'] == label and row['route'] == mc[i], 'MC decision')
            expected = {k:[metric_value(dict(task=label, **score_fields(rec, known[i][int(k)])))] for k in keys}
        for k, val in row['pre'].items():
            require(np.allclose(expected[k], val[:len(expected[k])], atol=1e-5, rtol=0), 'replay')
        row['archived'] = expected


def grouped(group, column, rng, with_before):
    """Index 0 is the point estimate, 1 to B are matched resamples with replacement."""
    n = len(group)
    keys = list(group[0]['trio'])
    nkeys = len(keys)
    arr = []
    for r in group:
        key = str(r['route'])
        direct = [r['pre']['1'], r['pre'][key], r['static'], r['trio'][key], r['trio']['1']]
        all_scores = direct + [r['trio'][k] for k in keys]
        if with_before:
            all_scores.extend(r['archived'][k] for k in keys)
        arr.append([int(k == key) for k in keys] + [scores[column] for scores in all_scores])
    arr = np.array(arr)
    require(np.isfinite(arr).all(), 'finite scores')
    estimates = np.empty((1+B, arr.shape[1]))
    estimates[0] = arr.mean(0)
    for start in range(1,B+1,100):
        block = estimates[start:start+100]
        draw = rng.integers(n,size=(len(block),n)) + n*np.arange(len(block))[:,None]
        weights = np.bincount(draw.ravel(), minlength=len(block)*n).reshape(len(block),n)
        block[:] = weights @ arr / n
    mass = estimates[:,:nkeys]
    estimates = estimates[:,nkeys:]
    # Every prompt can receive any path in the same group. The permutation
    # expectation is exact and each bootstrap draw re-estimates route frequencies.
    shuf = [(mass*estimates[:,i:i+nkeys]).sum(1) for i in range(5,estimates.shape[1],nkeys)]
    return np.column_stack([estimates[:,:5], *shuf])


def report(x, higher):
    s = 1 if higher else -1
    values = dict(zip(LABELS,x[0].tolist()))
    sf, dy, sf2, dy2, forced, shuffled = x.T[:6]
    diffs = dict(static_recovery=sf2-sf, trio_recovery=dy2-dy, trio_advantage_before=dy-sf,
                 trio_advantage_after=dy2-sf2, extra_recovery_trio=(dy2-dy)-(sf2-sf),
                 same_weights_routing=dy2-forced, same_path_training=forced-sf2,
                 matching_after=dy2-shuffled)
    if x.shape[1] == 7:
        diffs.update(matching_before=dy-x[:,6], matching_change=dy2-shuffled-(dy-x[:,6]))
    require(np.allclose(diffs['same_weights_routing']+diffs['same_path_training'],
                        diffs['trio_advantage_after']), 'decomposition')
    return dict(values=values, gains={k:dict(mean=float(s*v[0]), ci95=np.quantile(s*v[1:],[.025,.975]).tolist())
                                     for k,v in diffs.items()})


def summarize(phase,rows):
    groups = ('64','128','256','512') if phase == 'c4' else TASKS
    parts = {k:[r for r in rows if r['label'] == k] for k in groups}
    require(all(len(g) == (1024 if phase == 'c4' else 256) for g in parts.values()), 'balance')
    out = dict(routes={k:dict(Counter(r['route'] for r in g)) for k,g in parts.items()})
    fields = ('kl','nll','token_acc') if phase == 'c4' else ('question_acc',)
    for j,m in enumerate(fields):
        rng = np.random.default_rng(SEED)
        draws = {k:grouped(g,j,rng,m != 'token_acc') for k,g in parts.items()}
        higher = m.endswith('acc')
        out[m] = dict(equal_groups=report(np.mean(list(draws.values()),axis=0),higher),
                      strata={k:report(x,higher) for k,x in draws.items()})
    return out


def main(run, target):
    done = read(run/'done.json')
    cfg = read(run/'protocol.json')
    require(read(run/'status.json')['exit_code'] == 0 and done['protocol'] == sha256(run/'protocol.json')
            and cfg['script'] == sha256(ROOT/'tools/stage54_recover_expand_v1.py')
            and cfg['train'] == read(TRAIN/'done.json'), 'completion')
    _, pilot = audit(TRAIN)
    result = dict(training_pilot=pilot, expansion=done, mc_seed=cfg['mc_seed'],
                  n_c4=4096, n_mc=768, bootstrap=dict(B=B, seed=SEED, unit='document by length or question by task',
                  signs='positive is better for the named method or factor. Accuracies in fractions'))
    for phase in ('c4','mc'):
        rows = rows_for(run,phase,cfg,done)
        evidence(phase,cfg,rows)
        result[phase] = summarize(phase,rows)
        print(phase, json.dumps({k:v['equal_groups'] for k,v in result[phase].items() if k!='routes'}))
    write(target,result)


if __name__ == '__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
