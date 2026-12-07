"""Label Stage36 train/calibration only using the certified Stage33 worker.

The new holdout is never parsed or scored; preservation may hash its bytes.
Four GPUs/42 CPUs are
mandatory. The main run requires a verified 12-training-question probe with
identical sources, prepared input hash and bank. Existing files stay immutable.
"""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import argparse
from collections import Counter
from pathlib import Path
import time
import traceback

import torch
from route5_accuracy_labels_v2 import (ROOT, OBSERVATION_VERSION, REPEATS, TASKS,
    load, require, jsonl, labels_worker, summarize)
from full_context_experiment_v1 import (Workers, resources, preserve,
    verify_preserved, write, read_lines)
from horizontal_quality_v3 import pin_threads
from stage1_benchmark_v2 import sha256, stamp


def dependencies():
    names = ('route5_accuracy_labels_v2.py', 'route5_certified_cache_v1.py',
        'budget_runtime_v3.py', 'evaluate_full_context_four_gpu_v1.py',
        'full_context_core_v1.py', 'full_context_experiment_v1.py',
        'horizontal_data_v1.py', 'horizontal_quality_v3.py', 'prompt_permutation_core_v1.py',
        'prompt_fixed_core_v1.py', 'run_with_resources_v2.py', 'prepare_route5_expansion_v1.py')
    return [Path(__file__)] + [ROOT / 'tools' / name for name in names]


def prepared_inputs(directory, probe):
    manifest = load(directory / 'data_manifest.json')
    require(manifest['passed'] and load(directory / 'verification.json')['passed'], 'Preparation not verified')
    require(manifest['counts'] == {'train': 6144, 'calibration': 1536, 'holdout': 1536}, 'Wrong prepared population')
    for name in ('private_traincal_inputs.jsonl', 'bank.json'):
        require(sha256(directory / name) == manifest['artifact_sha256'][name], 'Prepared artifact changed: ' + name)
    records = read_lines(directory / 'private_traincal_inputs.jsonl')
    require(len(records) == 7680, 'Wrong fitting/calibration count')
    require(Counter(r['split'] for r in records) == {'train': 6144, 'calibration': 1536}, 'Holdout or unexpected split')
    require(len({r['global_id'] for r in records}) == len(records), 'Repeated question')
    if probe:
        records = [r for task in TASKS for r in [v for v in records
            if v['task'] == task and v['split'] == 'train'][:4]]
    for i, row in enumerate(records):
        row['input_index'] = i
    return manifest, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared-run', required=True, type=Path)
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--probe-run', type=Path)
    args = parser.parse_args()
    require(args.prepared_run.is_absolute(), 'Absolute prepared path required')
    cpus = resources(); require(len(set(cpus)) == 42, 'Expected four GPUs/42 CPUs')
    pin_threads(cpus[40:42]); torch.set_num_threads(2); torch.set_num_interop_threads(1)
    out = Path(os.environ['NEUROBYPASS_RUN_DIR'])
    require(out.is_dir() and not (out / 'protocol.json').exists(), 'Expected new launcher directory')
    hashes = {str(p): sha256(p) for p in dependencies()}
    manifest, records = prepared_inputs(args.prepared_run, args.probe)
    prepared_hashes = {name: sha256(args.prepared_run / name) for name in (
        'data_manifest.json', 'verification.json', 'private_traincal_inputs.jsonl', 'bank.json')}
    if not args.probe:
        require(args.probe_run is not None, 'Main requires passed probe')
        require(load(args.probe_run / 'verification.json')['passed'], 'Probe verification failed')
        require(load(args.probe_run / 'status.json')['exit_code'] == 0, 'Probe launcher failed')
        prior = load(args.probe_run / 'protocol.json')
        require(prior['probe'] and prior['source_sha256'] == hashes, 'Probe source mismatch')
        require(prior['prepared_sha256'] == prepared_hashes, 'Prepared data differs from probe')
    tracked = preserve(ROOT, out)
    bank = load(args.prepared_run / 'bank.json')
    require(bank['usable_for_main'] and [r['k'] for r in bank['routes']] == [12, 16, 20, 24], 'Wrong frozen bank')
    jsonl(out / 'private_inputs.jsonl', records)
    write(out / 'data_manifest.json', {'prepared_run': str(args.prepared_run),
        'prepared_sha256': prepared_hashes, 'records': len(records),
        'counts': dict(Counter(r['split'] for r in records)),
        'private_inputs_sha256': sha256(out / 'private_inputs.jsonl'),
        'probe': args.probe, 'new_holdout_parsed_or_scored': False,
        'contract': 'Only new train/calibration. Separate 1536-question holdout is not parsed or scored; integrity hashing may read its bytes.'})
    write(out / 'bank.json', bank)
    cfg = {'stage': 36, 'output': str(out), 'prepared_run': str(args.prepared_run),
        'prepared_sha256': prepared_hashes, 'model': manifest['model'], 'routes': bank['routes'],
        'bank_sha256': sha256(out / 'bank.json'), 'probe': args.probe,
        'source_sha256': hashes, 'observation_version': OBSERVATION_VERSION,
        'resources': '4 GPUs/42 CPUs: 10 per worker, 2 controller',
        'timing_repeats': REPEATS, 'holdout_parsed_or_scored': False,
        'cost_scope': 'Training proxy: resident-model full MC likelihood, fresh per-option cache, route-input transfer, synchronized median3. Excludes routing/setup/serialization. Not final throughput.',
        'model_contract': 'Frozen OPT13B FP16 SDPA and original K12/16/20/24 bank',
        'started_unix': time.time()}
    write(out / 'protocol.json', cfg)
    try:
        stamp('stage36_labels_begin', probe=args.probe, questions=len(records))
        with Workers(labels_worker, cfg) as workers:
            workers.receive(4, 'ready'); workers.send_all({'kind': 'labels'}); workers.receive(4, 'done')
        result = summarize(out, cfg, records)
        for path, digest in hashes.items():
            require(sha256(path) == digest, 'Source changed')
        for name, digest in prepared_hashes.items():
            require(sha256(args.prepared_run / name) == digest, 'Prepared source changed')
        verify_preserved(out, tracked)
        write(out / 'verification.json', {'passed': True, 'records': len(records),
            'preserved_files': len(tracked), 'holdout_parsed_or_scored': False,
            'scores_features_cache_and_resources_verified': True,
            'completed_unix': time.time()})
        stamp('stage36_labels_complete', probe=args.probe, questions=len(records),
            timing_seconds=result['timing_seconds_sum'])
    except BaseException:
        write(out / 'failure.json', {'traceback': traceback.format_exc(), 'unix': time.time()})
        raise


if __name__ == '__main__':
    main()
