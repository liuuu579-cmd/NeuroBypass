"""Stage36 nested 1536/6144 training-size control; train/calibration only.

Reuse the unchanged Stage34 light model, fold-local representation and
train-only three-fold regularization selection. All four models are saved.
No deployed policy or new holdout outcome is selected or evaluated here.
"""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import torch
from route5_accuracy_router_v2 import read_rows, save_json, save_rows, sha256, fit_cost_profile

ROOT = Path(__file__).resolve().parents[1]
TASKS = ('piqa', 'hellaswag', 'winogrande')
SEED = 360589


def small_training(rows):
    selected = []
    for index, task in enumerate(TASKS):
        group = [row for row in rows if row['task'] == task]
        if len(group) != 2048:
            raise ValueError('Expected2048 training questions per task')
        chosen = np.random.default_rng(SEED + index).permutation(len(group))[:512]
        selected += [group[i] for i in chosen]
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels-run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cpus = sorted(os.sched_getaffinity(0))[:2]
    os.sched_setaffinity(0, cpus); torch.set_num_threads(1); torch.set_num_interop_threads(1)
    labels = args.labels_run.resolve(); out = args.out.resolve()
    load = lambda path: json.loads(path.read_text())
    if not load(labels / 'verification.json')['passed'] or load(labels / 'status.json')['exit_code'] != 0:
        raise ValueError('Complete verified labels required')
    manifest = load(labels / 'labels_manifest.json')
    if not manifest['passed'] or manifest['probe']:
        raise ValueError('Main labels required')
    source = ROOT / 'tools/route5_light_router_v1.py'
    sources = {str(p): sha256(p) for p in (Path(__file__), source, ROOT / 'tools/route5_accuracy_router_v2.py')}
    input_path = Path(manifest['consolidated_labels_path'])
    if sha256(input_path) != manifest['consolidated_labels_sha256']:
        raise ValueError('Labels changed')
    rows = read_rows(input_path)
    if Counter(row['split'] for row in rows) != {'train': 6144, 'calibration': 1536}:
        raise ValueError('Wrong splits or unexpected holdout')
    if len({r['global_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate question')
    train = [r for r in rows if r['split'] == 'train']
    calibration = [r for r in rows if r['split'] == 'calibration']
    small = small_training(train)
    assert len(small) == 1536 and {r['global_id'] for r in small} <= {r['global_id'] for r in train}
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / 'protocol.json', {'stage': 36, 'training_sizes': [1536, 6144],
        'calibration_records': 1536, 'nested_sampling_seed': SEED,
        'models': ['light_bce', 'light_pairwise'], 'source_sha256': sources,
        'labels_manifest_sha256': sha256(labels / 'labels_manifest.json'),
        'labels_sha256': sha256(input_path), 'cpu_ids': cpus,
        'selection': 'Unchanged Stage34 train3fold relative-MSE regularization; same new calibration for both sizes',
        'new_holdout_parsed_or_scored': False, 'gpu_used': False, 'started_unix': time.time()})
    calibration_path = out / 'private_calibration_labels.jsonl'
    save_rows(calibration_path, calibration)
    results = []
    try:
        for size, group in ((1536, small), (6144, train)):
            train_path = out / f'private_train_n{size}_labels.jsonl'
            save_rows(train_path, group)
            save_json(out / f'train_n{size}_cost_profile.json', fit_cost_profile(group))
            child_out = out / f'n{size}'
            command = [sys.executable, '-B', '-u', str(source), '--train-file', str(train_path),
                '--calibration-file', str(calibration_path), '--out', str(child_out)]
            print(json.dumps({'event': 'data_scale_training_begin', 'train_records': size}), flush=True)
            with (out / f'n{size}.log').open('xb') as stream:
                completed = subprocess.run(command, cwd=ROOT, env=os.environ.copy(),
                    stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
            if completed.returncode != 0:
                raise RuntimeError(f'Training n{size} failed: exit{completed.returncode}')
            summary = load(child_out / 'training_summary.json')
            if not summary['passed'] or summary['holdout_access'] or summary['train_records'] != size:
                raise ValueError('Training receipt mismatch')
            results.append({'train_records': size, 'summary_path': str(child_out / 'training_summary.json'),
                'summary_sha256': sha256(child_out / 'training_summary.json'), 'arms': summary['arms']})
            print(json.dumps({'event': 'data_scale_training_complete', 'train_records': size}), flush=True)
        for path, digest in sources.items():
            assert sha256(path) == digest, 'Source changed'
        assert sha256(input_path) == manifest['consolidated_labels_sha256'], 'Source labels changed'
        assert not torch.cuda.is_initialized(), 'CPU trainer initialized CUDA'
        save_json(out / 'summary.json', {'passed': True, 'results': results,
            'new_holdout_parsed_or_scored': False, 'deployed_policies_selected': False,
            'next_gate': 'Measure router overhead, freeze both-size policies on new calibration, then new holdout once.',
            'completed_unix': time.time()})
        save_json(out / 'verification.json', {'passed': True, 'cpu_only': True,
            'nested_training_sizes': True, 'same_calibration': True, 'all_four_models_retained': True,
            'sources_and_input_preserved': True, 'new_holdout_parsed_or_scored': False})
    except BaseException:
        save_json(out / 'failure.json', {'traceback': traceback.format_exc(), 'unix': time.time()})
        raise


if __name__ == '__main__':
    main()
