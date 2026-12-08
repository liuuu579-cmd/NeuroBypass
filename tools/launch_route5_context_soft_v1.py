"""Finite Stage39 pipeline: context engineering probe, feature extraction, CPU fit.

Four GPUs/42 CPUs during extraction; two pinned CPUs for training. No holdout.
No retries after failed checks and no model/threshold selection after results.
"""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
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
    parser.add_argument('--gpus', default='0,1,2,3')
    parser.add_argument('--prefix', default='stage39_context_soft_20261208_01')
    parser.add_argument('--isolation-run', type=Path,
        default=ROOT / 'runs/stage36_nvml_isolation_20261207_01')
    args = parser.parse_args()
    assert args.prefix.replace('_', '').isalnum()
    gpu_ids = list(map(int, args.gpus.split(',')))
    assert len(gpu_ids) == len(set(gpu_ids)) == 4
    cpus = sorted(os.sched_getaffinity(0)); assert len(cpus) >= 42
    load = lambda path: json.loads(path.read_text())
    isolation = load(args.isolation_run / 'recovery_evidence.json'); assert isolation['passed']
    for name, value in isolation['isolated_files'].items():
        assert digest(args.isolation_run / name) == value['sha256']
    env = os.environ.copy()
    env['PATH'] = str(args.isolation_run / 'isolated_bin') + os.pathsep + env['PATH']
    env['LD_LIBRARY_PATH'] = str(args.isolation_run / 'isolated_lib')
    programs = [Path(__file__)] + [ROOT / 'tools' / name for name in (
        'extract_route5_context_v1.py', 'train_route5_context_soft_v1.py',
        'route5_soft_pair_core_v1.py', 'route5_direct_pair_metrics_v1.py',
        'route5_light_router_v1.py', 'semantic_prefix_core_v1.py', 'run_with_resources_v2.py')]
    hashes = {str(p): digest(p) for p in programs}
    paths = {name: ROOT / 'runs' / f'{args.prefix}_{name}' for name in ('probe', 'features', 'training')}
    logs = {name: ROOT / 'analysis' / f'{args.prefix}_{name}.log' for name in paths}
    protocol = ROOT / 'analysis' / f'{args.prefix}_pipeline_protocol.json'
    done = ROOT / 'analysis' / f'{args.prefix}_completion.json'
    assert not any(p.exists() for p in (*paths.values(), *logs.values(), protocol, done))
    save(protocol, {'source_sha256': hashes, 'gpu_request': args.gpus, 'gpu_phase_cpu_count': 42,
        'cpu_training_ids': cpus[40:42], 'stages': list(paths), 'holdout_parsed_or_scored': False,
        'all_four_arms_retained': True, 'started_unix': time.time()})
    stages = []
    try:
        for name in paths:
            for path, expected in hashes.items():
                assert digest(path) == expected, 'Source changed after launch'
            if name == 'training':
                command = ['taskset', '-c', ','.join(map(str, cpus[40:42])), sys.executable, '-B', '-u',
                    str(ROOT / 'tools/train_route5_context_soft_v1.py'), '--context-run', str(paths['features']),
                    '--out', str(paths['training'])]
            else:
                command = [sys.executable, '-B', '-u', str(ROOT / 'tools/run_with_resources_v2.py'),
                    '--gpus', args.gpus, '--run-dir', str(paths[name]), '--', sys.executable, '-B', '-u',
                    str(ROOT / 'tools/extract_route5_context_v1.py')]
                command += ['--probe'] if name == 'probe' else ['--probe-run', str(paths['probe'])]
            print(json.dumps({'event': 'stage39_begin', 'stage': name, 'log': str(logs[name])}), flush=True)
            with logs[name].open('xb') as stream:
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                    stdout=stream, stderr=subprocess.STDOUT)
                code = child.wait()
            stages.append({'stage': name, 'exit_code': code, 'run': str(paths[name]), 'log': str(logs[name])})
            if code != 0:
                raise RuntimeError(f'{name} failed with exit{code}; see{logs[name]}')
            assert load(paths[name] / 'verification.json')['passed']
            if name != 'training': assert load(paths[name] / 'status.json')['exit_code'] == 0
            print(json.dumps({'event': 'stage39_stage_complete', 'stage': name}), flush=True)
        save(done, {'passed': True, 'stages': stages, 'holdout_parsed_or_scored': False,
            'completed_unix': time.time()})
        print(json.dumps({'event': 'stage39_pipeline_complete', 'completion': str(done)}), flush=True)
    except BaseException:
        save(done, {'passed': False, 'stages': stages, 'traceback': traceback.format_exc(),
            'completed_unix': time.time()})
        raise


if __name__ == '__main__':
    main()
