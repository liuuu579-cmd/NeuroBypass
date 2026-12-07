"""Stage37 finite pipeline: calibrate/freeze, training probe, new holdout once.

Uses four idle GPUs with proportional42CPU reservation for every stage. A
failed stage stops the pipeline. All eight operating points and static controls
are retained. No automatic fitting, threshold retuning or retry after results.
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
    parser.add_argument('--prefix', default='stage37_scale_eval_20261207_01')
    parser.add_argument('--isolation-run', type=Path,
        default=ROOT / 'runs/stage36_nvml_isolation_20261207_01')
    args = parser.parse_args()
    assert args.prefix.replace('_', '').isalnum()
    gpu_ids = list(map(int, args.gpus.split(',')))
    assert len(gpu_ids) == len(set(gpu_ids)) == 4
    assert len(os.sched_getaffinity(0)) >= 42
    load = lambda path: json.loads(path.read_text())
    isolation = load(args.isolation_run / 'recovery_evidence.json')
    assert isolation['passed']
    for name, value in isolation['isolated_files'].items():
        assert digest(args.isolation_run / name) == value['sha256']
    env = os.environ.copy()
    env['PATH'] = str(args.isolation_run / 'isolated_bin') + os.pathsep + env['PATH']
    env['LD_LIBRARY_PATH'] = str(args.isolation_run / 'isolated_lib')
    programs = [Path(__file__)] + [ROOT / 'tools' / n for n in (
        'route5_scale_eval_v1.py', 'route5_scale_eval_summary_v1.py', 'run_with_resources_v2.py')]
    hashes = {str(p): digest(p) for p in programs}
    paths = {name: ROOT / 'runs' / f'{args.prefix}_{name}' for name in ('prepare', 'probe', 'main')}
    protocol = ROOT / 'analysis' / f'{args.prefix}_pipeline_protocol.json'
    done = ROOT / 'analysis' / f'{args.prefix}_completion.json'
    logs = {name: ROOT / 'analysis' / f'{args.prefix}_{name}.log' for name in paths}
    assert not any(p.exists() for p in (*paths.values(), *logs.values(), protocol, done))
    save(protocol, {'source_sha256': hashes, 'gpu_request': args.gpus, 'cpu_count': 42,
        'stages': ['prepare', 'probe', 'main'], 'new_holdout_repeats': 3,
        'all_four_models_and_eight_reference_policies': True,
        'no_holdout_retuning': True, 'isolation_receipt_sha256': digest(args.isolation_run / 'recovery_evidence.json'),
        'started_unix': time.time()})
    stages = []
    try:
        for name in ('prepare', 'probe', 'main'):
            for path, expected in hashes.items():
                assert digest(path) == expected, 'Program changed after launch'
            options = ['--phase', 'prepare'] if name == 'prepare' else [
                '--phase', 'evaluate', '--frozen-run', str(paths['prepare'])]
            if name == 'probe':
                options += ['--probe']
            if name == 'main':
                options += ['--probe-run', str(paths['probe'])]
            command = [sys.executable, '-B', '-u', str(ROOT / 'tools/run_with_resources_v2.py'),
                '--gpus', args.gpus, '--run-dir', str(paths[name]), '--', sys.executable, '-B', '-u',
                str(ROOT / 'tools/route5_scale_eval_v1.py'), *options]
            log = logs[name]
            print(json.dumps({'event': 'stage37_begin', 'stage': name, 'log': str(log)}), flush=True)
            with log.open('xb') as stream:
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                    stdout=stream, stderr=subprocess.STDOUT)
                code = child.wait()
            stages.append({'name': name, 'exit_code': code, 'run': str(paths[name]), 'log': str(log)})
            if code != 0:
                raise RuntimeError(f'{name} failed with exit{code}; see{log}')
            assert load(paths[name] / 'verification.json')['passed']
            assert load(paths[name] / 'status.json')['exit_code'] == 0
            print(json.dumps({'event': 'stage37_stage_complete', 'stage': name}), flush=True)
        save(done, {'passed': True, 'stages': stages, 'completed_unix': time.time()})
        print(json.dumps({'event': 'stage37_pipeline_complete', 'completion': str(done)}), flush=True)
    except BaseException:
        save(done, {'passed': False, 'stages': stages, 'traceback': traceback.format_exc(),
            'completed_unix': time.time()})
        raise


if __name__ == '__main__':
    main()
