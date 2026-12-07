"""Verified Stage36 label probe -> main labels -> two CPU training sizes.

No endless retries, system edits, or automatic holdout evaluation. The local
NVML workaround is checked by hashes and applied only to these subprocesses.
"""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared-run', required=True, type=Path)
    parser.add_argument('--probe-run', required=True, type=Path)
    parser.add_argument('--isolation-run', required=True, type=Path)
    parser.add_argument('--gpus', default='0,1,2,3')
    parser.add_argument('--prefix', default='stage36_expansion_20261207_01')
    args = parser.parse_args()
    assert args.prefix.replace('_', '').isalnum()
    assert len(set(map(int, args.gpus.split(',')))) == 4
    inherited = sorted(os.sched_getaffinity(0))
    assert len(inherited) >= 42
    load = lambda path: json.loads(path.read_text())
    assert load(args.probe_run / 'verification.json')['passed']
    assert load(args.probe_run / 'status.json')['exit_code'] == 0
    recovery = load(args.isolation_run / 'recovery_evidence.json')
    assert recovery['passed']
    for name, row in recovery['isolated_files'].items():
        assert digest(args.isolation_run / name) == row['sha256']
    env = os.environ.copy()
    env['PATH'] = str(args.isolation_run / 'isolated_bin') + os.pathsep + env['PATH']
    env['LD_LIBRARY_PATH'] = str(args.isolation_run / 'isolated_lib')
    programs = [Path(__file__)] + [ROOT / 'tools' / n for n in (
        'route5_expanded_labels_v1.py', 'train_route5_data_scale_v1.py',
        'route5_light_router_v1.py', 'route5_accuracy_router_v2.py', 'run_with_resources_v2.py')]
    hashes = {str(p): digest(p) for p in programs}
    main_out = ROOT / 'runs' / f'{args.prefix}_labels_main'
    train_out = ROOT / 'runs' / f'{args.prefix}_training'
    protocol_path = ROOT / 'analysis' / f'{args.prefix}_pipeline_protocol.json'
    done_path = ROOT / 'analysis' / f'{args.prefix}_completion.json'
    assert not any(p.exists() for p in (main_out, train_out, protocol_path, done_path))
    save(protocol_path, {'prepared_run': str(args.prepared_run), 'probe_run': str(args.probe_run),
        'gpu_ids': args.gpus, 'gpu_phase_cpu_count': 42, 'cpu_training_cores': inherited[40:42],
        'isolation_evidence_sha256': digest(args.isolation_run / 'recovery_evidence.json'),
        'source_sha256': hashes, 'stages': ['labels_main', 'cpu_train_n1536_n6144'],
        'new_holdout_evaluated': False, 'started_unix': time.time()})
    stages = []
    def run_stage(name, command):
        for path, expected in hashes.items():
            assert digest(path) == expected, 'Frozen program changed'
        log = ROOT / 'analysis' / f'{args.prefix}_{name}.log'
        print(json.dumps({'event': 'stage36_pipeline_stage_begin', 'stage': name, 'log': str(log)}), flush=True)
        with log.open('xb') as stream:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                stdout=stream, stderr=subprocess.STDOUT)
            code = child.wait()
        stages.append({'stage': name, 'pid': child.pid, 'exit_code': code, 'log': str(log)})
        if code:
            raise RuntimeError(f'{name} failed with exit{code}; see{log}')
    try:
        run_stage('labels_main', [sys.executable, '-B', '-u', str(ROOT / 'tools/run_with_resources_v2.py'),
            '--gpus', args.gpus, '--run-dir', str(main_out), '--', sys.executable, '-B', '-u',
            str(ROOT / 'tools/route5_expanded_labels_v1.py'), '--prepared-run', str(args.prepared_run),
            '--probe-run', str(args.probe_run)])
        assert load(main_out / 'verification.json')['passed']
        run_stage('training', ['taskset', '-c', ','.join(map(str, inherited[40:42])),
            sys.executable, '-B', '-u', str(ROOT / 'tools/train_route5_data_scale_v1.py'),
            '--labels-run', str(main_out), '--out', str(train_out)])
        assert load(train_out / 'verification.json')['passed']
        save(done_path, {'passed': True, 'stages': stages, 'labels_run': str(main_out),
            'training_run': str(train_out), 'holdout_evaluated': False,
            'completed_unix': time.time()})
        print(json.dumps({'event': 'stage36_pipeline_complete', 'completion': str(done_path)}), flush=True)
    except BaseException:
        save(done_path, {'passed': False, 'stages': stages, 'traceback': traceback.format_exc(),
            'completed_unix': time.time()})
        raise


if __name__ == '__main__':
    main()
