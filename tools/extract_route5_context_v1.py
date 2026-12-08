"""Stage39 frozen two-layer OPT features for existing train/calibration prompts.

Run with four GPUs/42 CPUs. A 12-training-prompt engineering probe must pass
before main extraction. No labels, head fitting, holdout parsing or routing
policy selection occur. Outputs are new exclusive files, never model weights.
"""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch
from full_context_experiment_v1 import (Workers, resources, setup_worker,
    thread_record, write)
from horizontal_quality_v3 import pin_threads
from route5_light_router_v1 import pool_embeddings
from semantic_prefix_core_v1 import hidden_prompt, load_prefix
from stage1_benchmark_v2 import sha256

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / 'runs/stage36_expanded_data_20261207_01'
DEFAULT_REFERENCE = ROOT / 'runs/stage38_direct_pair_20261208_01'
LATENCY_RECEIPT = ROOT / 'runs/stage37_scale_eval_20261207_01_prepare/routing_latency.json'
WIDTH = 5120 * 3 + 1
TASKS = ('piqa', 'hellaswag', 'winogrande')


def require(value, message):
    if not value:
        raise ValueError(message)


def load(path):
    return json.loads(Path(path).read_text())


def token_digest(values):
    return hashlib.sha256(np.asarray(values, dtype='<i8').tobytes()).hexdigest()


def jsonl(path, rows):
    with Path(path).open('x') as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + '\n')


def read_rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def dependencies():
    names = ('semantic_prefix_core_v1.py', 'route5_light_router_v1.py',
        'route5_accuracy_router_v2.py', 'adaptive_choice_core_v3.py',
        'deep_swap_core_v1.py', 'full_context_experiment_v1.py',
        'horizontal_quality_v3.py', 'stage1_benchmark_v2.py', 'run_with_resources_v2.py')
    return [Path(__file__)] + [ROOT / 'tools' / name for name in names]


def prepared_inputs(directory, reference):
    manifest_path = directory / 'data_manifest.json'
    manifest = load(manifest_path)
    require(manifest['passed'] and load(directory / 'verification.json')['passed'], 'Prepared data not verified')
    require(load(reference / 'verification.json')['passed'], 'Reference pooled run not verified')
    path = directory / 'private_traincal_inputs.jsonl'
    require(sha256(path) == manifest['artifact_sha256'][path.name], 'Prepared input changed')
    rows = read_rows(path)
    require(Counter(r['split'] for r in rows) == {'train': 6144, 'calibration': 1536}, 'Wrong input partitions')
    require(Counter((r['split'], r['task']) for r in rows) ==
        {(s, t): n for s, n in (('train', 2048), ('calibration', 512)) for t in TASKS}, 'Wrong task population')
    by_id = {r['global_id']: r for r in rows}
    require(len(by_id) == len(rows), 'Duplicate prompt IDs')
    # This prediction artifact supplies ordering metadata only, not targets or
    # model scores. Original target/answer fields never enter an extractor input.
    order_path = reference / 'private_six_pair_pca32_predictions.json'
    order_record = load(order_path)
    order = order_record['train_ids'] + order_record['calibration_ids']
    require(len(order_record['train_ids']) == 6144 and len(order_record['calibration_ids']) == 1536,
        'Wrong reference partition lengths')
    require(len(set(order)) == len(order) == 7680 and set(order) == set(by_id), 'Reference order population differs')
    require(all(by_id[i]['split'] == 'train' for i in order[:6144]) and
        all(by_id[i]['split'] == 'calibration' for i in order[6144:]), 'Reference split order differs')
    del order_record
    pooled_path = reference / 'private_pooled_features.npy'
    feature_receipt = load(reference / 'feature_receipt.json')
    require(feature_receipt['passed'] and feature_receipt['all_prompt_tokens_used'] and
        not feature_receipt['holdout_parsed_or_scored'], 'Wrong reference feature contract')
    require(sha256(pooled_path) == feature_receipt['pooled_sha256'], 'Reference pooled array changed')
    pooled = np.load(pooled_path, mmap_mode='r', allow_pickle=False)
    require(pooled.shape == (7680, WIDTH) and feature_receipt['shape'] == [7680, WIDTH], 'Wrong pooled reference shape')
    del pooled
    clean = []
    for index, identity in enumerate(order):
        row = by_id[identity]
        tokens = row['route_ids']
        require(1 <= len(tokens) <= 2048 and all(isinstance(v, int) and v >= 0 for v in tokens), 'Invalid full prompt tokens')
        clean.append({k: row[k] for k in ('global_id', 'task', 'split', 'route_ids',
            'router_input_sha256', 'content_sha256')})
        clean[-1].update({'reference_index': index, 'prompt_tokens': len(tokens), 'sequence_sha256': token_digest(tokens)})
    latency = load(LATENCY_RECEIPT)
    latency_ids = next(iter(latency.values()))['inputs']
    require(len(latency_ids) == len(set(latency_ids)) == 48 and
        all(row['inputs'] == latency_ids for row in latency.values()), 'Latency inputs differ across Stage37 arms')
    clean_by_id = {r['global_id']: r for r in clean}
    require(all(clean_by_id[i]['split'] == 'train' for i in latency_ids), 'Latency prompts must be training only')
    evidence = [manifest_path, directory / 'verification.json', path, order_path, pooled_path,
        reference / 'feature_receipt.json', reference / 'verification.json', LATENCY_RECEIPT]
    return clean, [clean_by_id[i] for i in latency_ids], manifest['model'], {
        str(p): sha256(p) for p in evidence}


def probe_inputs(rows):
    chosen = set()
    for task in TASKS:
        group = sorted((r for r in rows if r['split'] == 'train' and r['task'] == task),
            key=lambda r: (r['prompt_tokens'], r['reference_index']))
        for fraction in (.1, .35, .65, .9):
            chosen.add(group[int(fraction * (len(group) - 1))]['global_id'])
    result = [r for r in rows if r['global_id'] in chosen]
    require(len(result) == 12, 'Expected twelve distinct training probe prompts')
    used_lengths, references = set(), {}
    for rank in range(4):
        candidates = [r for r in result[rank::4] if r['prompt_tokens'] not in used_lengths]
        require(candidates, 'Probe reference lengths are not distinct')
        row = min(candidates, key=lambda r: abs(r['prompt_tokens'] - (64, 128, 256, 512)[rank]))
        used_lengths.add(row['prompt_tokens']); references[str(rank)] = row['global_id']
    return result, references


def model_evidence(directory):
    directory = Path(directory)
    index = directory / 'pytorch_model.bin.index.json'
    mapping = load(index)['weight_map']
    paths = [directory / 'config.json', index] + [directory / n for n in sorted(set(mapping.values()))]
    return {str(p): sha256(p) for p in paths}


def measure(prefix, record, device):
    torch.cuda.synchronize(device); begin = time.perf_counter()
    prompt = torch.tensor(record['route_ids'], dtype=torch.long, device=device)[None]
    hidden, embedding = hidden_prompt(prefix, prompt)
    pooled = pool_embeddings(hidden[0]).cpu().numpy()
    torch.cuda.synchronize(device); elapsed = time.perf_counter() - begin
    return pooled, embedding, elapsed


def worker(rank, cfg, inbox, messages):
    setup_worker(rank); device = f'cuda:{rank}'; out = Path(cfg['output'])
    records = read_rows(out / 'private_inputs.jsonl')[rank::4]
    latency = read_rows(out / 'private_latency_inputs.jsonl')
    reference = np.load(cfg['reference_pooled_path'], mmap_mode='r', allow_pickle=False)
    prefix = load_prefix(cfg['model'], device)
    require(next(prefix.parameters()).dtype == torch.float16, 'Expected frozen FP16 prefix')
    if cfg['probe']:
        from transformers import AutoModel
        record, = [r for r in records if r['global_id'] == cfg['probe_reference_ids'][str(rank)]]
        prompt = torch.tensor(record['route_ids'], dtype=torch.long, device=device)[None]
        with torch.inference_mode():
            hidden, _ = hidden_prompt(prefix, prompt)
            model = AutoModel.from_pretrained(cfg['model'], local_files_only=True,
                torch_dtype=torch.float16, attn_implementation='sdpa').to(device).eval().requires_grad_(False)
            original = model(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                use_cache=False, output_hidden_states=True, return_dict=True).hidden_states[2]
            maximum = float((hidden - original).abs().max())
            require(torch.equal(hidden, original), 'Prefix differs from full OPT hidden_states[2]')
        write(out / f'prefix_reference_{rank}.json', {'passed': True, 'rank': rank,
            'global_id': record['global_id'], 'prompt_tokens': record['prompt_tokens'],
            'full_prompt_used': True, 'hidden_states2_exact': True, 'maximum_error': maximum,
            'final_layer_norm_absent': prefix.final_layer_norm is None})
        del model, hidden, original, prompt; gc.collect(); torch.cuda.empty_cache()
    with torch.inference_mode():
        for record in latency[:4]:
            pooled, embedding, _ = measure(prefix, record, device)
            del pooled, embedding
    messages.put({'kind': 'ready', 'rank': rank})
    require(inbox.get() == {'kind': 'extract'}, 'Wrong extraction barrier')
    timings = []
    with torch.inference_mode():
        for repeat in range(3):
            for record in latency:
                pooled, embedding, elapsed = measure(prefix, record, device)
                timings.append(elapsed); del pooled, embedding
        features, elapsed_values, errors = [], [], []
        for number, record in enumerate(records):
            require(token_digest(record['route_ids']) == record['sequence_sha256'], 'Prompt tokens changed')
            pooled, embedding, elapsed = measure(prefix, record, device)
            require(embedding.shape == (1, record['prompt_tokens'], 5120), 'Prefix ignored full prompt')
            require(pooled.shape == (WIDTH,) and pooled.dtype == np.float32 and np.isfinite(pooled).all(), 'Invalid hidden2 pooled feature')
            old = pool_embeddings(embedding[0]).cpu().numpy()
            expected = reference[record['reference_index']]
            maximum = float(np.abs(old - expected).max())
            require(np.allclose(old, expected, atol=5e-5, rtol=1e-5), 'Input embedding differs from Stage38 pooled reference')
            features.append(pooled); elapsed_values.append(elapsed); errors.append(maximum)
            del embedding, old
            if (number + 1) % 128 == 0 or number + 1 == len(records):
                messages.put({'kind': 'progress', 'rank': rank, 'phase': 'context_features',
                    'records': number + 1, 'total': len(records)})
    path = out / f'private_context_{rank}.npz'
    with path.open('xb') as stream:
        np.savez(stream, ids=np.asarray([r['global_id'] for r in records], dtype=str),
            raw=np.stack(features).astype(np.float32), seconds=np.asarray(elapsed_values, dtype=np.float64),
            splits=np.asarray([r['split'] for r in records], dtype=str),
            tasks=np.asarray([r['task'] for r in records], dtype=str),
            prompt_tokens=np.asarray([r['prompt_tokens'] for r in records], dtype=np.int32),
            sequence_sha256=np.asarray([r['sequence_sha256'] for r in records], dtype=str))
    write(out / f'worker_{rank}.json', {'passed': True, 'rank': rank, 'records': len(records),
        'sha256': sha256(path), 'all_prompt_tokens_used': True, 'all_sequence_hashes_verified': True,
        'embedding_reference_max_error': max(errors), 'embedding_reference_atol': 5e-5,
        'embedding_reference_rtol': 1e-5, 'latency': {'training_records': 48, 'repeats': 3,
            'samples': len(timings), 'mean_seconds': float(np.mean(timings)),
            'median_seconds': float(np.median(timings)), 'p95_seconds': float(np.quantile(timings, .95)),
            'seconds': timings, 'input_ids': [r['global_id'] for r in latency],
            'scope': 'Full input tensor/H2D, frozen two layers, all-token pooling and CPU feature transfer; excludes loading, warmup, head and task inference.'},
        **thread_record()})
    del prefix, reference, features; gc.collect(); torch.cuda.empty_cache()
    messages.put({'kind': 'done', 'rank': rank}); require(inbox.get() is None, 'Unexpected second extraction')


def finalize(out, cfg, records):
    wanted = {r['global_id']: r for r in records}; values = {}; receipts = []
    for rank in range(4):
        path = out / f'private_context_{rank}.npz'; receipt = load(out / f'worker_{rank}.json')
        require(receipt['passed'] and sha256(path) == receipt['sha256'], 'Worker output changed')
        require(receipt['cpu_ids'] == resources()[rank*10:(rank+1)*10] and receipt['threads'] == 10, 'Worker CPU mismatch')
        with np.load(path, allow_pickle=False) as block:
            ids = block['ids'].tolist()
            require(ids == [r['global_id'] for r in records[rank::4]], 'Worker ordering differs')
            require(block['raw'].shape == (len(ids), WIDTH) and block['raw'].dtype == np.float32,
                'Wrong extracted shape or dtype')
            require(np.isfinite(block['raw']).all() and np.isfinite(block['seconds']).all()
                and (block['seconds'] > 0).all(), 'Nonfinite features or timing')
            for index, identity in enumerate(ids):
                require(identity not in values, 'Duplicate extracted ID')
                row = wanted[identity]
                require(block['splits'][index] == row['split'] and block['tasks'][index] == row['task']
                    and block['prompt_tokens'][index] == row['prompt_tokens']
                    and block['sequence_sha256'][index] == row['sequence_sha256'], 'Feature input provenance differs')
                values[identity] = (block['raw'][index].copy(), float(block['seconds'][index]))
        receipts.append(receipt)
    require(set(values) == set(wanted), 'Missing features')
    path = out / 'private_context_all.npz'
    with path.open('xb') as stream:
        np.savez(stream, ids=np.asarray([r['global_id'] for r in records], dtype=str),
            raw=np.stack([values[r['global_id']][0] for r in records]),
            seconds=np.asarray([values[r['global_id']][1] for r in records], dtype=np.float64),
            splits=np.asarray([r['split'] for r in records], dtype=str),
            tasks=np.asarray([r['task'] for r in records], dtype=str),
            prompt_tokens=np.asarray([r['prompt_tokens'] for r in records], dtype=np.int32),
            sequence_sha256=np.asarray([r['sequence_sha256'] for r in records], dtype=str))
    write(out / 'summary.json', {'passed': True, 'probe': cfg['probe'], 'records': len(records),
        'split_counts': dict(Counter(r['split'] for r in records)), 'shape': [len(records), WIDTH],
        'pooled_path': str(path), 'pooled_sha256': sha256(path),
        'feature': 'Frozen OPT hidden_states[2], complete visible prompt, no final LayerNorm; all-token mean/std/half-difference/log-length pooling.',
        'reference_order': 'Stage38 train6144 followed by calibration1536; probe is an order-preserving training subset.',
        'embedding_reference_max_error': max(r['embedding_reference_max_error'] for r in receipts),
        'training_latency_by_rank': {str(r['rank']): r['latency'] for r in receipts},
        'no_head_training': True, 'label_outcomes_used': False, 'holdout_parsed_or_scored': False,
        'speedup_claimed': False, 'completed_unix': time.time()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--probe-run', type=Path)
    parser.add_argument('--prepared-run', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--reference-pooled-run', type=Path, default=DEFAULT_REFERENCE)
    args = parser.parse_args()
    cpus = resources(); require(len(set(cpus)) == 42, 'Four GPUs require exactly42 CPU cores')
    pin_threads(cpus[40:42]); torch.set_num_threads(2); torch.set_num_interop_threads(1)
    out = Path(os.environ['NEUROBYPASS_RUN_DIR'])
    require(out.is_dir() and not (out / 'protocol.json').exists(), 'New launcher output directory required')
    try:
        rows, latency, model, evidence = prepared_inputs(args.prepared_run.resolve(), args.reference_pooled_run.resolve())
        model_hashes = model_evidence(model)
        sources = {str(p): sha256(p) for p in dependencies()}
        records, references = probe_inputs(rows) if args.probe else (rows, {})
        cfg = {'stage': 39, 'output': str(out), 'probe': args.probe, 'model': model,
            'source_sha256': sources, 'input_sha256': evidence, 'model_sha256': model_hashes,
            'records': len(records), 'probe_reference_ids': references,
            'reference_pooled_path': str(args.reference_pooled_run.resolve() / 'private_pooled_features.npy'),
            'cpu_count': 42, 'gpu_count': 4, 'no_head_training': True,
            'holdout_parsed_or_scored': False, 'label_outcomes_used': False,
            'created_unix': time.time()}
        if not args.probe:
            require(args.probe_run is not None, 'Main requires passed training probe')
            require(load(args.probe_run / 'verification.json')['passed'] and
                load(args.probe_run / 'status.json')['exit_code'] == 0, 'Probe incomplete')
            prior = load(args.probe_run / 'protocol.json')
            require(prior['probe'] and prior['records'] == 12, 'Wrong probe scope')
            for key in ('source_sha256', 'input_sha256', 'model_sha256'):
                require(prior[key] == cfg[key], 'Probe provenance changed: ' + key)
            for rank in range(4):
                require(load(args.probe_run / f'prefix_reference_{rank}.json')['hidden_states2_exact'], 'Full model prefix check missing')
        jsonl(out / 'private_inputs.jsonl', records)
        jsonl(out / 'private_latency_inputs.jsonl', latency)
        cfg['extraction_inputs_sha256'] = sha256(out / 'private_inputs.jsonl')
        cfg['latency_inputs_sha256'] = sha256(out / 'private_latency_inputs.jsonl')
        write(out / 'protocol.json', cfg)
        with Workers(worker, cfg) as workers:
            workers.receive(4, 'ready'); workers.send_all({'kind': 'extract'}); workers.receive(4, 'done')
        finalize(out, cfg, records)
        for path, digest in {**sources, **evidence, **model_hashes}.items():
            require(sha256(path) == digest, 'Existing source/input/model changed: ' + path)
        require(sha256(out / 'private_inputs.jsonl') == cfg['extraction_inputs_sha256'] and
            sha256(out / 'private_latency_inputs.jsonl') == cfg['latency_inputs_sha256'], 'Extraction inputs changed')
        write(out / 'verification.json', {'passed': True, 'probe': args.probe, 'records': len(records),
            'source_input_model_hashes_preserved': True, 'all_tokens_used': True,
            'embedding_reference_verified': True, 'resources_verified': True,
            'holdout_parsed_or_scored': False, 'label_outcomes_used': False,
            'no_head_training': True, 'completed_unix': time.time()})
        print(json.dumps({'event': 'stage39_context_extraction_complete', 'probe': args.probe,
            'records': len(records), 'out': str(out)}), flush=True)
    except BaseException:
        write(out / 'failure.json', {'traceback': traceback.format_exc(), 'unix': time.time()})
        raise


if __name__ == '__main__':
    main()
