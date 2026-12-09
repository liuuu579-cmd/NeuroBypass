"""Stage41: add TRAIN800-selected K14/18/22 to the immutable four-route bank.

Two complete one-swap steps per new K. Existing K12/16/20/24 are unchanged.
Run with the four-GPU/42-CPU resource wrapper. Never parse task evaluation data.
"""
import os
for _n in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_n] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import argparse
from collections import Counter
from pathlib import Path
import torch
from full_context_data_v1 import Records
from full_context_experiment_v1 import Workers, preserve, resources, verify_preserved, write
from horizontal_quality_v3 import pin_threads
from route5_accuracy_bank_v1 import (ROOT, STAGE32, TRAINING, historical_inputs,
    import_train_cache, refine, freeze, remember, load)
from run_static_attribution_four_gpu_v1 import Controller
from stage1_benchmark_v2 import sha256, stamp
from static_attribution_search_core_v1 import assert_mask

BANK_RUN = ROOT / 'runs/stage33_route5_accuracy_20261116_03_bank_main'
KS = (12, 14, 16, 18, 20, 22, 24)


def sources():
    names = ('route5_accuracy_bank_v1.py', 'run_static_attribution_four_gpu_v1.py',
        'static_attribution_gpu_v1.py', 'static_attribution_search_core_v1.py',
        'full_context_experiment_v1.py', 'full_context_data_v1.py',
        'prompt_fixed_core_v1.py', 'full_context_core_v1.py', 'run_with_resources_v2.py')
    return {str(p): sha256(p) for p in [Path(__file__)] + [ROOT/'tools'/n for n in names]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--probe-run', type=Path)
    args = parser.parse_args()
    cpus = resources(); pin_threads(cpus[40:42])
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    out = Path(os.environ['NEUROBYPASS_RUN_DIR'])
    hashes = sources()
    if not args.probe:
        assert args.probe_run is not None
        prior = load(args.probe_run/'protocol.json')
        assert prior['probe'] and prior['source_sha256'] == hashes
        assert load(args.probe_run/'gpu_work_complete.json')['passed']
        assert load(args.probe_run/'status.json')['exit_code'] == 0
    tracked = preserve(ROOT, out)
    protocol, path20, _, _, history = historical_inputs(STAGE32)
    oldbank = remember(BANK_RUN/'bank.json', history)
    assert oldbank['usable_for_main'] and not oldbank['probe']
    assert load(BANK_RUN/'gpu_work_complete.json')['bank_sha256'] == sha256(BANK_RUN/'bank.json')
    assert load(BANK_RUN/'status.json')['exit_code'] == 0
    assert sha256(oldbank['protocol']) == oldbank['protocol_sha256']
    bank_protocol = remember(BANK_RUN/'protocol.json', history)
    assert bank_protocol['train_ids'] == protocol['train_ids']
    for filename, digest in bank_protocol['source_sha256'].items():
        assert sha256(filename) == digest
    original = remember(TRAINING/'protocol.json', history)
    extension = remember(BANK_RUN/'global_extension_22.json', history)
    assert extension['path'][:20] == path20 and not extension['probe_truncated']
    data = Records(protocol['data_run'])
    train = list(protocol['train_ids'])
    assert len(train) == 800 and all(data.rows[i]['split'] == 'train' for i in train)
    assert sha256(Path(protocol['data_run'])/'data_manifest.json') == protocol['data_manifest_sha256']
    if args.probe:
        picked = sorted(set(min(train, key=lambda i: (abs(data.rows[i]['prompt_length']-n), i))
            for n in (64, 128, 256, 512, 1024, 2016)))
        train = sorted(set(picked + train[:max(0, 8-len(picked))]))
    starts = {}
    for k in (14, 18, 22):
        global_path = path20 if k < 20 else extension['path']
        starts[k] = [
            {'name': 'G800_global_prefix', 'skips': list(assert_mask(global_path[:k], k)),
             'source': str(STAGE32/'results.json') if k < 20 else str(BANK_RUN/'global_extension_22.json'),
             'selection': 'Frozen original TRAIN800 global greedy prefix.'},
            {'name': 'G128_global_prefix', 'skips': list(assert_mask(original['global_path'][:k], k)),
             'source': str(TRAINING/'protocol.json'),
             'selection': 'Frozen historical TRAIN128 prefix; compared again on TRAIN800.'}]
    cfg = {'stage': 41, 'output': str(out), 'model': protocol['model'],
        'data_run': protocol['data_run'], 'train_ids': train, 'validation_ids': [],
        'probe_samples': train, 'probe': args.probe, 'global_path': path20,
        'ks': list(KS), 'new_ks': [14, 18, 22], 'protected': [0, 1], 'depth': 40,
        'full_prompt': True, 'continuation_tokens': 32, 'local_steps': 2,
        'starting_candidates': starts, 'source_sha256': hashes,
        'frozen_four_bank_sha256': sha256(BANK_RUN/'bank.json'),
        'data_manifest_sha256': protocol['data_manifest_sha256'],
        'objective': 'Original TRAIN800 document-mean full-vocabulary KL(teacher||candidate).',
        'resources': '4 GPUs/42 CPU cores; worker10/controller2',
        'selection': 'No task answers, calibration or holdout selection. Two complete neighborhoods per new K.',
        'probe_policy': 'At most8 TRAIN rows and4 neighbors per step; engineering only.',
        'cost_policy': 'Historical verified scores reused; report historical provenance and incremental costs separately.'}
    write(out/'protocol.json', cfg)
    from static_attribution_gpu_v1 import worker
    with Workers(worker, cfg) as workers:
        workers.receive(4, 'ready')
        control = Controller(workers, cfg)
        imported = []
        if not args.probe:
            for folder in (STAGE32, BANK_RUN):
                imported.append({'directory': str(folder), **import_train_cache(control, folder, protocol, history)})
        write(out/'imported_train_cache.json', {'sources': imported, 'probe': args.probe})
        routes_by_k = {r['k']: dict(r) for r in oldbank['routes']}
        for k in (14, 18, 22):
            stamp('stage41_search_k_begin', k=k, probe=args.probe)
            mask, origin = refine(control, k, starts[k], args.probe)
            routes_by_k[k] = freeze(control, k, mask, origin, KS.index(k))
            write(out/f'frozen_K{k}.json', routes_by_k[k])
        totals = Counter()
        for task in control.tasks:
            for key in ('logical_candidates', 'new_candidates', 'cache_hits',
                        'logical_candidate_document_scores', 'actual_candidate_document_scores'):
                totals[key] += task[key]
            for receipt in task['workers']:
                for key in ('wall_seconds', 'executed_layer_tokens', 'teacher_setup_docs'):
                    totals[key] += receipt['stats'][key]
        write(out/'search_task_index.json', {'tasks': [
            {key: task[key] for key in ('task_id', 'stage', 'logical_candidates', 'new_candidates')}
            for task in control.tasks], 'incremental_costs': dict(totals)})
    routes = []
    for k in KS:
        route = routes_by_k[k]; route['index'] = len(routes); routes.append(route)
    for old in oldbank['routes']:
        route = routes_by_k[old['k']]
        assert {k:v for k,v in old.items() if k != 'index'} == {k:v for k,v in route.items() if k != 'index'}
    for filename, digest in {**history, **hashes}.items():
        assert sha256(filename) == digest
    write(out/'historical_input_sha256.json', history)
    verify_preserved(out, tracked)
    write(out/'bank.json', {'schema': 'route5_fine_bank_v1', 'routes': routes,
        'model': cfg['model'], 'depth': 40, 'protected': [0, 1], 'probe': args.probe,
        'usable_for_main': not args.probe, 'selection_documents': len(train),
        'selection_split': 'original TRAIN only', 'selection_objective': cfg['objective'],
        'nested_required': False, 'global_optimality_claimed': False,
        'old_four_masks_unchanged': True, 'source_sha256': hashes,
        'protocol_sha256': sha256(out/'protocol.json'), 'incremental_search_costs': dict(totals)})
    write(out/'gpu_work_complete.json', {'passed': True, 'probe': args.probe,
        'bank_sha256': sha256(out/'bank.json'), 'original_files_preserved': len(tracked)})
    stamp('stage41_bank_complete', probe=args.probe, train_kl={r['k']:r['train_kl'] for r in routes})


if __name__ == '__main__':
    main()
