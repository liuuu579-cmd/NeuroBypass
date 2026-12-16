"""Stage42 runtime test for the frozen shared-MLP seven-route policy.

Four-GPU probe/main. The router, candidate routes and threshold are refit or
loaded without consulting calibration answers. Calibration labels are used
only to verify the frozen decision replay and score equivalence. No holdout is
opened. Static K12 and dynamic full-prompt routing use the same requests.
"""
import os
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
              'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_name] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

from budget_runtime_v3 import Runtime
from full_context_core_v1 import prompt_embeddings
from full_context_experiment_v1 import (Workers, preserve, read_lines, resources,
    setup_worker, thread_record, verify_preserved, write)
from horizontal_quality_v3 import pin_threads
from route5_accuracy_labels_v2 import load, primary_values, require
from route5_certified_cache_v1 import cached_score
from route5_compact_resident_v1 import CompactResident
from route5_direct_pair_router_v1 import representation, transform
from route5_light_router_v1 import pool_embeddings
from stage1_benchmark_v2 import sha256, stamp
from train_route5_shared_mlp_stage42_v1 import (MAX_EPOCHS, PATIENCE, SEED,
    make_model, read_json, train_one)

ROOT = Path(__file__).resolve().parents[1]
STAGE42 = ROOT / 'runs/stage42_shared_mlp_20261216_01'
LABELS = ROOT / 'runs/stage41_fine_20261209_01_labels_main'
FEATURES = ROOT / 'runs/stage38_direct_pair_20261208_01'
KS = [12, 14, 16, 18, 20, 22, 24]
LAM = .08
ORDER_SEED = 420587


def state_digest(model, pca_weight, pca_bias):
    h = hashlib.sha256()
    for name, value in [('pca_weight', pca_weight), ('pca_bias', pca_bias)]:
        h.update(name.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    for name, value in model.state_dict().items():
        h.update(name.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def write_jsonl(path, rows):
    with Path(path).open('x') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def fit_frozen_router():
    feature_path = FEATURES / 'private_pooled_features.npy'
    raw = np.load(feature_path, mmap_mode='r')
    feature_meta = read_json(FEATURES / 'private_six_pair_pca32_predictions.json')
    labels = read_lines(LABELS / 'private_labels.jsonl')
    if feature_meta['train_ids'] + feature_meta['calibration_ids'] != [r['global_id'] for r in labels]:
        raise RuntimeError('Feature-label identities changed')
    train_y = np.array([r['correct'] for r in labels[:6144]], dtype=np.float32)
    cal_y = np.array([r['correct'] for r in labels[6144:]], dtype=np.float32)
    train_tasks = np.array([r['task'] for r in labels[:6144]])
    task_names = sorted(set(train_tasks.tolist()))
    task_ids = {v: i for i, v in enumerate(task_names)}
    task_codes = np.array([task_ids[v] for v in train_tasks])
    rep = representation(raw[:6144], SEED, components=32)
    x_train = transform(raw[:6144], rep).astype(np.float32)
    x_cal = transform(raw[6144:], rep).astype(np.float32)
    seed = SEED + 900
    fit, valid = train_test_split(np.arange(len(train_y)), test_size=.15,
        random_state=seed, stratify=task_codes)
    _, receipt = train_one(x_train[fit], train_y[fit], x_train[valid],
                           train_y[valid], seed)
    epochs = receipt['best_epoch']
    torch.manual_seed(seed + 1)
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=.01)
    criterion = torch.nn.BCEWithLogitsLoss()
    xt = torch.as_tensor(x_train, dtype=torch.float32)
    yt = torch.as_tensor(train_y, dtype=torch.float32)
    order_gen = torch.Generator(device='cpu').manual_seed(seed + 31)
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(xt), generator=order_gen)
        for start in range(0, len(order), 256):
            idx = order[start:start + 256]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xt[idx]), yt[idx])
            loss.backward(); optimizer.step()
    model.eval()
    with torch.inference_mode():
        pcal = torch.sigmoid(model(torch.as_tensor(x_cal, dtype=torch.float32))).numpy()
    policy = read_json(STAGE42 / 'frozen_policy.json')['policy']
    require(policy == {'kind': 'mlp_policy', 'lambda': LAM}, 'Stage42 policy is not the frozen MLP policy')
    work = (40 - np.array(KS)) / 28.
    expected_indices = (pcal - LAM * work[None, :]).argmax(axis=1).astype(int)
    costs = np.array([r['cost_seconds'] for r in labels[6144:]], dtype=float)
    idx = np.arange(len(cal_y))
    dynamic_correct = int(cal_y[idx, expected_indices].sum())
    route_counts = {str(k): int((np.array(KS)[expected_indices] == k).sum()) for k in KS}
    require(dynamic_correct == STAGE42_SUMMARY['calibration']['correct'],
            'Refit MLP calibration correctness differs from Stage42')
    require(route_counts == STAGE42_SUMMARY['calibration']['route_counts'],
            'Refit MLP calibration routes differ from Stage42')
    require(abs(float(costs[idx, expected_indices].sum()) -
        (STAGE42_SUMMARY['calibration']['cost_proxy_seconds'] - .0009 * len(cal_y))) < 1e-7,
        'Refit MLP calibration cost differs from Stage42')
    pca_weight = torch.as_tensor(rep['weight'], dtype=torch.float32)
    pca_bias = torch.as_tensor(rep['bias'], dtype=torch.float32)
    tensor_sha = state_digest(model, pca_weight, pca_bias)
    checkpoint = {'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
        'pca_weight': pca_weight, 'pca_bias': pca_bias, 'lambda': LAM,
        'ks': KS, 'tensor_sha256': tensor_sha, 'best_epoch': epochs}
    return checkpoint, expected_indices, labels, receipt


# Summary is loaded at module initialization, before worker spawn.
STAGE42_SUMMARY = read_json(STAGE42 / 'summary.json')


class RuntimeRouter(torch.nn.Module):
    def __init__(self, checkpoint, device):
        super().__init__()
        self.model = make_model()
        self.model.load_state_dict(checkpoint['state_dict'])
        self.model.to(device).eval().requires_grad_(False)
        self.register_buffer('pca_weight', checkpoint['pca_weight'].to(device))
        self.register_buffer('pca_bias', checkpoint['pca_bias'].to(device))
        self.register_buffer('work', torch.tensor((40 - np.array(KS)) / 28., dtype=torch.float32, device=device))
        self.lam = float(checkpoint['lambda'])

    def route(self, embedding):
        pooled = pool_embeddings(embedding)
        latent = F.linear(pooled, self.pca_weight, self.pca_bias)
        probabilities = torch.sigmoid(self.model(latent))
        return int(torch.argmax(probabilities - self.lam * self.work))


def worker(rank, cfg, inbox, messages):
    setup_worker(rank)
    from transformers import AutoModelForCausalLM
    out = Path(cfg['out'])
    records = read_lines(out / 'private_inputs.jsonl')[rank::4]
    label_map = {r['global_id']: r for r in read_lines(out / 'private_labels.jsonl')}
    expected_routes = json.loads((out / 'private_route_choices.json').read_text())
    model = AutoModelForCausalLM.from_pretrained(cfg['model'], local_files_only=True,
        torch_dtype=torch.float16, attn_implementation='sdpa').eval().requires_grad_(False)
    runtime = Runtime(model, f'cuda:{rank}')
    device = runtime.device
    checkpoint = torch.load(out / 'private_router.pth', map_location='cpu', weights_only=True)
    router = RuntimeRouter(checkpoint, device).eval().requires_grad_(False)
    routes = cfg['routes']
    messages.put({'kind': 'ready', 'rank': rank})
    require(inbox.get() == {'kind': 'run'}, 'Unexpected worker barrier')
    trials = []
    policies = cfg['policies']
    with torch.inference_mode():
        for repeat in range(cfg['repeats']):
            shift = (rank + repeat) % len(policies)
            ordered = policies[shift:] + policies[:shift]
            for policy in ordered:
                runtime.empty()
                torch.cuda.synchronize(device)
                tick = time.perf_counter()
                if policy['kind'] == 'static':
                    runtime.activate(routes[0]['skips'], True)
                    compact = None
                else:
                    runtime.activate([], False)
                    compact = CompactResident(model, [r['skips'] for r in routes])
                torch.cuda.synchronize(device)
                setup_seconds = time.perf_counter() - tick
                torch.cuda.reset_peak_memory_stats(device)

                requests = []
                torch.cuda.synchronize(device)
                started = time.perf_counter()
                for record in records:
                    input_ids = torch.tensor(record['route_ids'], dtype=torch.long, device=device)[None]
                    if policy['kind'] == 'static':
                        route_index = 0
                        result = cached_score(model, record, [], device)
                    else:
                        embed = prompt_embeddings(model, input_ids)[0]
                        route_index = router.route(embed)
                        del embed
                        require(route_index == int(expected_routes[record['global_id']]),
                                'GPU MLP decision differs from frozen CPU decision')
                        with compact.route(route_index):
                            result = cached_score(model, record, [], device)
                    actual = primary_values(record, result['scores'])
                    reference = label_map[record['global_id']]['routes'][route_index]
                    require(np.allclose(result['scores'], reference['scores'], rtol=0, atol=1e-6),
                            'Timed model scores differ from certified labels')
                    require(actual['correct'] == reference['correct'], 'Timed correctness differs')
                    requests.append({'global_id': record['global_id'], 'route_index': route_index,
                        'k': routes[route_index]['k'], 'correct': actual['correct'],
                        'peak_kv_bytes': result['peak_kv_bytes']})
                    del input_ids
                torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - started
                trial = {'name': policy['name'], 'kind': policy['kind'], 'repeat': repeat,
                    'rank': rank, 'records': len(records), 'dataset_seconds': elapsed,
                    'setup_seconds': setup_seconds,
                    'accuracy': float(np.mean([r['correct'] for r in requests])),
                    'mean_k': float(np.mean([r['k'] for r in requests])),
                    'route_counts': {str(k): int(sum(r['k'] == k for r in requests)) for k in KS},
                    'peak_allocated_bytes': int(torch.cuda.max_memory_allocated(device)),
                    'peak_reserved_bytes': int(torch.cuda.max_memory_reserved(device)),
                    'requests': requests}
                write(out / f'private_trial_{rank}_{repeat}_{policy["name"]}.json', trial)
                trials.append({k: v for k, v in trial.items() if k != 'requests'})
                del compact
                gc.collect()
                messages.put({'kind': 'progress', 'rank': rank, 'phase': 'stage42_timing',
                    'policy': policy['name'], 'repeat': repeat, 'seconds': elapsed})
    runtime.empty()
    write(out / f'worker_{rank}.json', {'passed': True, 'rank': rank,
        'trials': trials, **thread_record()})
    messages.put({'kind': 'done', 'rank': rank})
    require(inbox.get() is None, 'Unexpected trailing command')


def main():
    global STAGE42_SUMMARY
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--probe', action='store_true')
    ap.add_argument('--probe-run', type=Path)
    args = ap.parse_args()
    cpus = resources()
    pin_threads(cpus[40:42]); torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    out = Path(os.environ['NEUROBYPASS_RUN_DIR'])
    tracked = preserve(ROOT, out)
    train_receipt = load(STAGE42 / 'verification.json')
    require(train_receipt['passed'] and STAGE42_SUMMARY['passes_locked_calibration_gate'],
            'Stage42 router has not passed the frozen calibration gate')
    require(load(LABELS / 'verification.json')['passed'], 'Stage41 labels are not verified')
    bank = load(LABELS / 'bank.json')
    require([r['k'] for r in bank['routes']] == KS, 'Wrong candidate routes')
    all_inputs = read_lines(LABELS / 'private_inputs.jsonl')
    labels = read_lines(LABELS / 'private_labels.jsonl')
    inputs = [r for r in all_inputs if r['split'] == 'calibration']
    cal_labels = [r for r in labels if r['split'] == 'calibration']
    require(len(inputs) == len(cal_labels) == 1536 and
        [r['global_id'] for r in inputs] == [r['global_id'] for r in cal_labels],
        'Calibration input/label mismatch')
    order = np.random.default_rng(ORDER_SEED).permutation(len(inputs))
    inputs = [inputs[i] for i in order]; cal_labels = [cal_labels[i] for i in order]
    if args.probe:
        # Eight examples per task, selected before any timing or score reads.
        chosen = []
        for task in sorted({r['task'] for r in inputs}):
            group = [r for r in inputs if r['task'] == task]
            chosen.extend(group[:8])
        chosen_ids = {r['global_id'] for r in chosen}
        inputs = [r for r in inputs if r['global_id'] in chosen_ids]
        chosen_labels = {r['global_id']: r for r in cal_labels}
        cal_labels = [chosen_labels[r['global_id']] for r in inputs]
    else:
        if args.probe_run is None:
            raise ValueError('Main run requires a passed --probe-run')
        require(load(args.probe_run / 'verification.json')['passed'], 'GPU probe verification failed')
        require(load(args.probe_run / 'status.json')['exit_code'] == 0, 'GPU probe did not complete')

    # All source/input identities are frozen before the GPU workers start.
    dependencies = [Path(__file__), ROOT / 'tools/train_route5_shared_mlp_stage42_v1.py',
        ROOT / 'tools/route5_direct_pair_router_v1.py', ROOT / 'tools/route5_light_router_v1.py',
        ROOT / 'tools/route5_compact_resident_v1.py', ROOT / 'tools/route5_certified_cache_v1.py',
        ROOT / 'tools/budget_runtime_v3.py', ROOT / 'tools/full_context_core_v1.py',
        ROOT / 'tools/full_context_experiment_v1.py', ROOT / 'tools/run_with_resources_v2.py']
    input_paths = [STAGE42 / 'summary.json', STAGE42 / 'frozen_policy.json',
        STAGE42 / 'verification.json', LABELS / 'bank.json', LABELS / 'private_inputs.jsonl',
        LABELS / 'private_labels.jsonl', LABELS / 'verification.json',
        FEATURES / 'private_pooled_features.npy', FEATURES / 'feature_receipt.json',
        FEATURES / 'private_six_pair_pca32_predictions.json']
    hashes = {str(p): sha256(p) for p in dependencies + input_paths}
    checkpoint, route_indices, all_label_rows, fit_receipt = fit_frozen_router()
    require(not torch.cuda.is_initialized(), 'CPU route refit initialized CUDA')
    expected_all = {r['global_id']: int(route_indices[i])
        for i, r in enumerate([r for r in all_label_rows if r['split'] == 'calibration'])}
    choices = {r['global_id']: expected_all[r['global_id']] for r in inputs}
    torch.save(checkpoint, out / 'private_router.pth')
    write(out / 'private_route_choices.json', choices)
    write_jsonl(out / 'private_inputs.jsonl', inputs)
    write_jsonl(out / 'private_labels.jsonl', cal_labels)

    # Refit/replay must reproduce the Stage42 CPU calibration result exactly.
    full_choices = np.array([expected_all[r['global_id']] for r in
        [r for r in all_label_rows if r['split'] == 'calibration']], dtype=int)
    full_y = np.array([r['correct'] for r in all_label_rows if r['split'] == 'calibration'])
    full_cost = np.array([r['cost_seconds'] for r in all_label_rows if r['split'] == 'calibration'])
    total_correct = int(full_y[np.arange(len(full_y)), full_choices].sum())
    route_counts = {str(k): int((np.array(KS)[full_choices] == k).sum()) for k in KS}
    require(total_correct == STAGE42_SUMMARY['calibration']['correct'] and
            route_counts == STAGE42_SUMMARY['calibration']['route_counts'],
            'Final MLP refit did not reproduce calibration route behavior')
    if args.probe_run:
        prior = load(args.probe_run / 'protocol.json')
        require(prior['source_input_sha256'] == hashes and
                prior['router_tensor_sha256'] == checkpoint['tensor_sha256'],
                'Probe source/model differs from the main run')

    policies = [{'name': 'static_K12', 'kind': 'static'},
                {'name': 'stage42_shared_mlp', 'kind': 'dynamic'}]
    cfg = {'out': str(out), 'model': bank['model'], 'routes': bank['routes'],
        'policies': policies, 'repeats': 1 if args.probe else 3,
        'source_input_sha256': hashes, 'router_tensor_sha256': checkpoint['tensor_sha256'],
        'full_calibration_route_counts': route_counts,
        'full_calibration_correct': total_correct,
        'probe': args.probe, 'input_count': len(inputs),
        'scope': 'Previously consumed 1536-question development calibration; no holdout access.',
        'timing': 'Full prompt embedding and MLP route plus resident route execution, compared with physical K12; fresh KV cache per option. Model and layout setup reported separately.'}
    write(out / 'protocol.json', cfg)
    if args.probe:
        with Workers(worker, cfg) as workers:
            workers.receive(4, 'ready'); workers.send_all({'kind': 'run'}); workers.receive(4, 'done')
        write(out / 'verification.json', {'passed': True, 'probe': True,
            'frozen_calibration_replay': True, 'dynamic_route_decisions_replayed': True,
            'certified_model_scores_replayed': True, 'holdout_parsed_or_scored': False,
            'source_and_input_hashes_preserved': all(sha256(p) == d for p, d in hashes.items()),
            'router_tensor_sha256': checkpoint['tensor_sha256']})
        stamp('stage42_gpu_probe_complete', records=len(inputs))
        return

    with Workers(worker, cfg) as workers:
        workers.receive(4, 'ready'); workers.send_all({'kind': 'run'}); workers.receive(4, 'done')
    all_trials = []
    for rank in range(4):
        receipt = load(out / f'worker_{rank}.json')
        allowed = cpus[rank * 10:(rank + 1) * 10]
        require(receipt['passed'] and receipt['cpu_ids'] == allowed and receipt['threads'] == 10,
                'Worker resource affinity mismatch')
        require(all(set(v) <= set(allowed) for v in receipt['thread_cpu_ids'].values()),
                'Worker thread escaped CPU allocation')
        all_trials += receipt['trials']

    summary_rows = []
    for policy in policies:
        selected = [t for t in all_trials if t['name'] == policy['name']]
        require(len(selected) == 12 and all(t['records'] == 384 for t in selected),
                'Incomplete 4-GPU timing coverage')
        parallel = [max(t['dataset_seconds'] for t in selected if t['repeat'] == repeat)
                    for repeat in range(3)]
        serial = [sum(t['dataset_seconds'] for t in selected if t['repeat'] == repeat)
                  for repeat in range(3)]
        correct = sum(int(t['accuracy'] * t['records']) for t in selected if t['repeat'] == 0)
        for rank in range(4):
            rank_trials = [t for t in selected if t['rank'] == rank]
            require(len(rank_trials) == 3 and len({t['accuracy'] for t in rank_trials}) == 1,
                    'Nondeterministic policy accuracy across repeats')
        route_counts = {str(k): int(sum(t['route_counts'][str(k)] for t in selected if t['repeat'] == 0)) for k in KS}
        summary_rows.append({'name': policy['name'], 'records': 1536,
            'accuracy': correct / 1536, 'correct': correct,
            'parallel_wall_seconds_median': float(np.median(parallel)),
            'parallel_wall_seconds_repeats': parallel,
            'serial_equivalent_seconds_median': float(np.median(serial)),
            'serial_equivalent_seconds_repeats': serial,
            'setup_seconds_median_per_gpu': float(np.median([t['setup_seconds'] for t in selected])),
            'mean_k': float(np.mean([t['mean_k'] for t in selected if t['repeat'] == 0])),
            'route_counts': route_counts,
            'peak_allocated_bytes_max': max(t['peak_allocated_bytes'] for t in selected),
            'peak_reserved_bytes_max': max(t['peak_reserved_bytes'] for t in selected)})
    baseline = next(r for r in summary_rows if r['name'] == 'static_K12')
    for row in summary_rows:
        row['time_saving_vs_static_K12'] = 1 - row['parallel_wall_seconds_median'] / baseline['parallel_wall_seconds_median']
        row['delta_pp_vs_static_K12'] = 100 * (row['accuracy'] - baseline['accuracy'])
    for path, expected in hashes.items():
        require(sha256(path) == expected, 'Benchmark source/input changed')
    verify_preserved(out, tracked)
    result = {'passed': True, 'probe': False, 'policies': summary_rows,
        'gpu_indices': [1, 2, 3, 4], 'cpu_ids': cpus,
        'scope': cfg['scope'], 'timing': cfg['timing'], 'holdout_parsed_or_scored': False,
        'router_tensor_sha256': checkpoint['tensor_sha256'],
        'note': 'Calibration is previously consumed development data. Timing is real GPU wall time, but does not establish a new held-out quality result.'}
    write(out / 'summary.json', result)
    write(out / 'verification.json', {'passed': True, 'probe': False,
        'timed_scores_exactly_replayed': True, 'frozen_policy_decisions_replayed': True,
        'source_and_inputs_preserved': True, 'holdout_parsed_or_scored': False})
    report = [
        '# Stage42：共享 MLP 路由器实测计时', '',
        '在既有 1,536 题开发校准集上，用同一组题交错比较静态 K12 与 Stage42 冻结共享 MLP 路由。动态时间包含全文 embedding、路由计算、层选择和选择题评分；模型加载与布局准备单独记录。四卡并行墙钟为主指标，另报串行等价时间。', '',
        '| 方案 | 正确率 | 相对 K12 | 平均 K | 4卡墙钟秒 | 相对耗时变化 | 峰值显存 GiB |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for row in summary_rows:
        report.append(f"| {row['name']} | {row['accuracy']*100:.2f}% | {row['delta_pp_vs_static_K12']:+.3f} pp | {row['mean_k']:.2f} | {row['parallel_wall_seconds_median']:.3f} | {-row['time_saving_vs_static_K12']*100:+.2f}% | {row['peak_allocated_bytes_max']/1024**3:.2f} |")
    report += ['', '校准集已用于之前的开发和策略选择，因此这里只能判断工程吞吐是否值得继续，不能作为独立质量结论。未读取留出集。', '',
        '运行目录：`runs/stage42_shared_mlp_20261216_01_main`；程序：`tools/measure_route5_shared_mlp_stage42_v3.py`。']
    (ROOT / 'analysis/STAGE42_SHARED_MLP_RUNTIME_20261216.zh-CN.md').write_text('\n'.join(report) + '\n')
    stamp('stage42_gpu_timing_complete', policies=summary_rows)


if __name__ == '__main__':
    main()
