"""Finite Stage41 continuation after seven-route static search completes.

Waits for the already-launched bank search, then runs frozen label probe/main,
CPU OOF/calibration analysis, report generation, and additive publication.
Every stage is bounded and stops on failure; no held-out inputs are opened.
"""
import os
for _n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_n]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import hashlib, json, subprocess, sys, time, traceback
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PY='/home/liushenyu/anaconda3/envs/traindata/bin/python'
BANK=ROOT/'runs/stage41_fine_20261209_01_bank_main'
PREPARED=ROOT/'runs/stage36_expanded_data_20261207_01'
ISO=ROOT/'runs/stage36_nvml_isolation_20261207_01'
ANALYSIS=ROOT/'analysis'
COMPLETE=ANALYSIS/'stage41_fine_pipeline_completion.json'
INHERITED_CPUS=sorted(os.sched_getaffinity(0))

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path): return json.loads(Path(path).read_text())
def save(path,value):
    with Path(path).open('x') as f: json.dump(value,f,ensure_ascii=False,indent=2); f.write('\n')

def run(name,argv,env,stages):
    log=ANALYSIS/f'stage41_fine_pipeline_{name}.log'
    if log.exists(): raise FileExistsError(log)
    print(json.dumps({'event':'stage41_pipeline_stage_begin','name':name,'log':str(log)}),flush=True)
    with log.open('x') as stream:
        child=subprocess.Popen(['taskset','-c',','.join(map(str,INHERITED_CPUS))]+argv,
            cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
            stdout=stream,stderr=subprocess.STDOUT)
        try:
            code=child.wait(timeout=12*3600)
        except subprocess.TimeoutExpired:
            # The resource wrapper forwards SIGTERM to its model process group.
            child.terminate()
            try: child.wait(timeout=60)
            except subprocess.TimeoutExpired: child.kill(); child.wait()
            raise TimeoutError(f'{name} exceeded 12 hours; see {log}')
    stages.append({'name':name,'argv':argv,'exit_code':code,'log':str(log)})
    if code: raise RuntimeError(f'{name} failed with exit code {code}; see {log}')
    print(json.dumps({'event':'stage41_pipeline_stage_done','name':name}),flush=True)

def wait_bank(timeout=36*3600):
    end=time.monotonic()+timeout
    status=BANK/'status.json'
    while time.monotonic()<end:
        if status.exists():
            try: row=load(status)
            except json.JSONDecodeError:
                time.sleep(1)
                continue
            if row.get('state')=='failed':
                raise RuntimeError(f'Fine bank launcher failed: {row}')
            if row.get('exit_code') is not None:
                if row['exit_code']!=0: raise RuntimeError(f'Fine bank search failed: {row}')
                if not load(BANK/'gpu_work_complete.json')['passed']:
                    raise RuntimeError('Fine bank completion receipt did not pass')
                return
        time.sleep(20)
    raise TimeoutError('Fine bank search exceeded 36 hours')

def main():
    if COMPLETE.exists(): raise FileExistsError(COMPLETE)
    if len(INHERITED_CPUS)<42 or not {40,41}<=set(INHERITED_CPUS):
        raise RuntimeError('Launch controller from the normal server affinity; workers need42 CPU cores')
    os.sched_setaffinity(0,{40,41})
    ANALYSIS.mkdir(parents=True,exist_ok=True)
    evidence=load(ISO/'recovery_evidence.json')
    if not evidence['passed']: raise RuntimeError('NVML isolation evidence did not pass')
    for name,row in evidence['isolated_files'].items():
        if sha(ISO/name)!=row['sha256']: raise RuntimeError('NVML isolated file changed: '+name)
    env=os.environ.copy()
    env['PATH']=str(ISO/'isolated_bin')+os.pathsep+env['PATH']
    env['LD_LIBRARY_PATH']=str(ISO/'isolated_lib')
    source_names=('route5_fine_bank_v1.py','route5_fine_labels_v1.py','train_route5_fine_v2.py',
        'measure_route5_fine_v1.py','report_route5_fine_v2.py','launch_route5_fine_pipeline_v1.py',
        'publish_verified_blobs_v10.py','run_with_resources_v2.py')
    hashes={str(ROOT/'tools'/n):sha(ROOT/'tools'/n) for n in source_names}
    save(ANALYSIS/'stage41_fine_pipeline_protocol.json',{'source_sha256':hashes,
        'stages':['wait_existing_bank','labels_probe','labels_main','cpu_diagnostics_training',
            'conditional_calibration_runtime','report','additive_publication'],
        'gpu_ids':[0,1,2,3],'gpu_cpu_limit':42,'cpu_only_affinity':[40,41],
        'bank_wait_limit_hours':36,'stage_limit_hours':12,'holdout_parsed_or_scored':False,
        'started_unix':time.time()})
    def checked_run(name,argv):
        for path,digest in hashes.items():
            if sha(path)!=digest: raise RuntimeError('Frozen source changed: '+path)
        run(name,argv,env,stages)
    stages=[]; started=time.time()
    try:
        wait_bank()
        probe=ROOT/'runs/stage41_fine_20261209_01_labels_probe'
        main_labels=ROOT/'runs/stage41_fine_20261209_01_labels_main'
        base=[PY,'-B','-u',str(ROOT/'tools/run_with_resources_v2.py'),'--gpus','0,1,2,3']
        label_program=str(ROOT/'tools/route5_fine_labels_v1.py')
        checked_run('labels_probe',base+['--run-dir',str(probe),'--',PY,'-B','-u',label_program,
            '--prepared-run',str(PREPARED),'--bank-run',str(BANK),'--probe'])
        if not load(probe/'verification.json')['passed'] or load(probe/'status.json')['exit_code']!=0:
            raise RuntimeError('Label engineering probe did not pass')
        checked_run('labels_main',base+['--run-dir',str(main_labels),'--',PY,'-B','-u',label_program,
            '--prepared-run',str(PREPARED),'--bank-run',str(BANK),'--probe-run',str(probe)])
        if not load(main_labels/'verification.json')['passed'] or load(main_labels/'status.json')['exit_code']!=0:
            raise RuntimeError('Main seven-route labels did not pass')
        router=ROOT/'runs/stage41_fine_20261209_01_router_cpu'
        checked_run('router_cpu',['taskset','-c','40,41',PY,'-B','-u',str(ROOT/'tools/train_route5_fine_v2.py'),
            '--labels-run',str(main_labels),'--out',str(router)])
        if not load(router/'verification.json')['passed']: raise RuntimeError('Router verification failed')
        from measure_route5_fine_v1 import candidates
        timing=ROOT/'runs/stage41_fine_20261209_01_timing'
        selected=candidates(load(router/'summary.json'))
        if selected:
            checked_run('timing',base+['--run-dir',str(timing),'--',PY,'-B','-u',
                str(ROOT/'tools/measure_route5_fine_v1.py'),'--training-run',str(router),'--labels-run',str(main_labels)])
            if not load(timing/'verification.json')['passed']: raise RuntimeError('Timing failed')
        else:
            save(timing.parent/(timing.name+'_skipped.json'),{'passed':True,
                'reason':'No TRAIN-selected policy passed locked calibration <=1pp loss and >=1% proxy saving.',
                'training_summary_sha256':sha(router/'summary.json')})
        checked_run('report',['taskset','-c','40,41',PY,'-B','-u',str(ROOT/'tools/report_route5_fine_v2.py'),
            '--bank-run',str(BANK),'--labels-run',str(main_labels),'--training-run',str(router),
            '--timing-run',str(timing),'--out',str(ROOT/'analysis/STAGE41_FINE_ACTION_RESULTS_20261209.zh-CN.md')])
        report=ROOT/'analysis/STAGE41_FINE_ACTION_RESULTS_20261209.zh-CN.md'
        public_files=['tools/route5_fine_bank_v1.py','tools/route5_fine_labels_v1.py',
            'tools/train_route5_fine_v2.py','tools/launch_route5_fine_pipeline_v1.py',
            'tools/measure_route5_fine_v1.py','tools/report_route5_fine_v2.py',
            'analysis/STAGE41_FINE_ACTION_PROTOCOL_20261209.zh-CN.md',
            'analysis/STAGE41_FINE_ACTION_RESULTS_20261209.zh-CN.md']
        manifest=ANALYSIS/'stage41_fine_publication_manifest.json'
        save(manifest,public_files)
        receipt=ANALYSIS/'stage41_fine_publication_receipt.json'
        checked_run('publication',['taskset','-c','40,41',PY,'-B','-u',
            str(ROOT/'tools/publish_verified_blobs_v10.py'),'--root',str(ROOT),
            '--repo','liuuu579-cmd/NeuroBypass','--files',str(manifest),
            '--message','Add fine-grained Route5 pruning actions and evaluation',
            '--receipt',str(receipt)])
        publication=load(receipt)
        save(COMPLETE,{'passed':True,'stages':stages,'bank_run':str(BANK),
            'labels_run':str(main_labels),'router_run':str(router),'report':str(report),
            'publication':publication,'started_unix':started,'completed_unix':time.time(),
            'holdout_parsed_or_scored':False})
        print(json.dumps({'event':'stage41_pipeline_complete','publication':publication}),flush=True)
    except BaseException:
        save(COMPLETE,{'passed':False,'stages':stages,'started_unix':started,
            'completed_unix':time.time(),'traceback':traceback.format_exc(),
            'failed_stage_log':stages[-1]['log'] if stages else None})
        raise

if __name__=='__main__': main()
