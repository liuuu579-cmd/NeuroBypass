"""CPU-only, append-only Stage36 partitions excluding prior and validation inputs.

The new holdout is serialized separately and never scored here. Sampling uses
visible text and encoding validity, not model scores or correctness. The four
static masks and full-visible-prompt scoring contract are unchanged.
"""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoTokenizer
from route5_accuracy_labels_v2 import (TASKS, OBSERVATION_VERSION, encode_full_question,
    input_fingerprints, visible_question, require, jsonl, load)
from horizontal_data_v1 import DATA, read_dataset
from full_context_experiment_v1 import write
from stage1_benchmark_v2 import sha256

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / 'runs/stage33_route5_accuracy_20261116_03_labels_main'
SPLITS = (('train', 2048), ('calibration', 512), ('holdout', 512))
SEED = 360579
TEXT_COLUMNS = {
    'piqa': ['goal', 'sol1', 'sol2'],
    'hellaswag': ['activity_label', 'ctx_a', 'ctx_b', 'endings'],
    'winogrande': ['sentence', 'option1', 'option2'],
}


def dependencies():
    return [Path(__file__)] + [ROOT / 'tools' / name for name in (
        'route5_accuracy_labels_v2.py', 'evaluate_full_context_four_gpu_v1.py',
        'horizontal_data_v1.py', 'full_context_experiment_v1.py', 'stage1_benchmark_v2.py')]


def identities(rows):
    return ({r['global_id'] for r in rows}, {r['router_input_sha256'] for r in rows},
            {r['content_sha256'] for r in rows})


def audit_partition(rows, previous, excluded_prompt, excluded_content):
    ids, prompts, contents = identities(rows)
    require(len(rows) == len(ids) == len(prompts) == len(contents), 'Duplicate new identity/content')
    for actual, prior in zip((ids, prompts, contents), previous):
        require(not actual & prior, 'Previous Stage33 overlap')
    require(not prompts & excluded_prompt and not contents & excluded_content, 'Validation overlap')
    for record in rows:
        require(record['source_split'] == 'train', 'Unexpected data source')
        require(1 <= len(record['route_ids']) <= 2048, 'Invalid full prompt length')
        require(not any(record['truncated_context_tokens']), 'Truncated scoring context')
        require(len(record['sequence_ids']) == len(record['target_lengths']) == len(record['normalization_lengths']),
                'Invalid option coverage')
        require(all(n > 0 for n in record['normalization_lengths']), 'Empty normalization')
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    cpus = sorted(os.sched_getaffinity(0))[:2]
    os.sched_setaffinity(0, cpus)
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=False)
    sources = {str(p): sha256(p) for p in dependencies()}
    original_manifest = load(OLD / 'data_manifest.json')
    require(sha256(OLD / 'private_inputs.jsonl') == original_manifest['private_inputs_sha256'], 'Prior input hash changed')
    prior = []
    with (OLD / 'private_inputs.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            # Historical holdout is read solely for duplicate exclusion, not its
            # answers, labels, model outcomes, embedding features or scores.
            prior.append({key: row[key] for key in ('global_id', 'router_input_sha256', 'content_sha256')})
    previous = identities(prior)
    require(len(prior) == 2688, 'Wrong previous population')
    bank = load(OLD / 'bank.json')
    require(bank['usable_for_main'] and [r['k'] for r in bank['routes']] == [12, 16, 20, 24], 'Unexpected bank')
    inputs = {str(OLD / name): sha256(OLD / name) for name in ('private_inputs.jsonl', 'data_manifest.json', 'bank.json')}
    for task in TASKS:
        for split in ('train', 'validation'):
            path = DATA[task] / f'{task}-{split}.arrow'
            digest = sha256(path)
            old_key = 'source_sha256' if split == 'train' else 'validation_exclusion_sha256'
            require(digest == original_manifest['source'][task][old_key], 'Dataset source changed')
            inputs[str(path)] = digest
    write(out / 'protocol.json', {'stage': 36, 'source_sha256': sources, 'inputs_sha256': inputs,
        'seed': SEED, 'splits_per_task': dict(SPLITS), 'cpus': cpus, 'torch_threads': 1,
        'gpu_used': False, 'bank_changed': False, 'observation_version': OBSERVATION_VERSION,
        'selection': 'Fixed-seed permutation; text-only duplicate exclusions and full-context encoding validity',
        'holdout_contract': 'New train-source examples excluding all Stage33 partitions and official validation text. Separate file; not scored or used for model selection.',
        'model': bank['model'], 'started_unix': time.time()})
    tokenizer = AutoTokenizer.from_pretrained(bank['model'], local_files_only=True, use_fast=False)
    excluded_prompt, excluded_content = set(), set()
    for task in TASKS:
        # The loader exposes only text columns from the public validation split.
        for raw in read_dataset(task, 'validation').select_columns(TEXT_COLUMNS[task]):
            prompt, content = input_fingerprints(task, raw)
            excluded_prompt.add(prompt); excluded_content.add(content)
    seen_prompt = set(previous[1]) | excluded_prompt
    seen_content = set(previous[2]) | excluded_content
    selected, provenance = [], {}
    for task_index, task in enumerate(TASKS):
        dataset = read_dataset(task, 'train')
        pool, rejected = [], Counter()
        for raw_index in np.random.default_rng(SEED + task_index).permutation(len(dataset)):
            index = int(raw_index); raw = dataset[index]
            prompt_hash, content_hash = input_fingerprints(task, raw)
            if prompt_hash in seen_prompt or content_hash in seen_content:
                rejected['old_or_validation_or_new_duplicate'] += 1; continue
            route_ids = tokenizer.encode(visible_question(task, raw), add_special_tokens=True)
            if not 1 <= len(route_ids) <= 2048:
                rejected['full_prompt_out_of_range'] += 1; continue
            try:
                record = encode_full_question(task, raw, index, tokenizer)
            except ValueError as error:
                rejected['encoding:' + str(error)] += 1; continue
            require(all(n > 0 for n in record['normalization_lengths']), 'Empty option text')
            record.update({'route_ids': route_ids, 'router_input_sha256': prompt_hash,
                'content_sha256': content_hash, 'source_split': 'train',
                'global_id': task + ':train:' + str(index) + ':' + content_hash[:16]})
            seen_prompt.add(prompt_hash); seen_content.add(content_hash)
            pool.append(record)
            if len(pool) == sum(n for _, n in SPLITS):
                break
        require(len(pool) == sum(n for _, n in SPLITS), 'Insufficient unique source examples: ' + task)
        offset = 0
        for split, count in SPLITS:
            for record in pool[offset:offset + count]:
                record['split'] = split
                selected.append(record)
            offset += count
        provenance[task] = {'population': len(dataset), 'selected': len(pool),
            'rejections_before_quota': dict(rejected), 'seed': SEED + task_index}
        print(json.dumps({'event': 'prepared_task', 'task': task, 'records': len(pool)}), flush=True)
    audit_partition(selected, previous, excluded_prompt, excluded_content)
    selected.sort(key=lambda r: (r['task'], list(dict(SPLITS)).index(r['split']), r['sample']))
    artifacts, by_split = {}, {}
    for split, per_task in SPLITS:
        rows = [r for r in selected if r['split'] == split]
        require(len(rows) == 3 * per_task, 'Wrong split size')
        by_split[split] = rows
        for i, row in enumerate(rows):
            row['partition_index'] = i
        path = out / f'private_{split}_inputs.jsonl'
        jsonl(path, rows); artifacts[path.name] = sha256(path)
    # Only the fitting/calibration inputs enter the label-generation worker.
    traincal = by_split['train'] + by_split['calibration']
    for i, row in enumerate(traincal):
        row['input_index'] = i
    jsonl(out / 'private_traincal_inputs.jsonl', traincal)
    artifacts['private_traincal_inputs.jsonl'] = sha256(out / 'private_traincal_inputs.jsonl')
    write(out / 'bank.json', bank); artifacts['bank.json'] = sha256(out / 'bank.json')
    for path, digest in {**sources, **inputs}.items():
        require(sha256(path) == digest, 'Original source/input changed: ' + path)
    require(not torch.cuda.is_initialized(), 'CPU preparation initialized CUDA')
    manifest = {'passed': True, 'model': bank['model'], 'counts': dict(Counter(r['split'] for r in selected)),
        'source': provenance, 'artifact_sha256': artifacts, 'source_sha256': sources,
        'input_sha256': inputs, 'old_records_excluded': len(prior),
        'validation_text_only': True, 'old_label_outcomes_used': False,
        'prior_overlap': 0, 'within_new_overlap': 0, 'official_validation_overlap': 0,
        'router_prompt_tokens': {'minimum': min(len(r['route_ids']) for r in selected),
            'maximum': max(len(r['route_ids']) for r in selected),
            'total': sum(len(r['route_ids']) for r in selected)},
        'estimated_traincal_feature_bytes': sum(len(r['route_ids']) for r in traincal) * 5120 * 2,
        'holdout_evaluated': False, 'gpu_used': False, 'cpu_ids': cpus,
        'completed_unix': time.time()}
    write(out / 'data_manifest.json', manifest)
    write(out / 'verification.json', {'passed': True, 'source_and_input_hashes_preserved': True,
        'full_prompt_and_no_scoring_truncation': True, 'split_disjointness_verified': True,
        'cpu_only': True, 'holdout_unscored': True})
    print(json.dumps({'event': 'stage36_preparation_complete', 'out': str(out),
        'counts': manifest['counts'], 'holdout_evaluated': False}), flush=True)


if __name__ == '__main__':
    main()
