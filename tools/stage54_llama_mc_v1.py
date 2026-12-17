"""Stage 54 Llama 2 pilot. Route once per prompt, then score all continuations.

Run from a single inference worker. The original model is restored even on
failure. The private output contains per-item scores, never token sequences.
"""
import hashlib
import json
import math
import operator
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from evaluate_full_context_four_gpu_v1 import encode_full_question
from horizontal_data_v1 import DATA, read_dataset, wiki_windows
from prompt_permutation_core_v1 import metric_value, score_fields
from stage1_benchmark_v2 import sha256

REFERENCE = Path(__file__).resolve().parents[1] / 'runs/stage29_literature_20261113_01_main'
MANIFEST_SHA = '1b911472f57e09487e4719825da501c9309c1d5d64f4d971aef91314614bd0af'
TASKS = ('piqa', 'hellaswag', 'winogrande')
WIKI = 'wikitext_conditional'
SEED = 540579
N = 128


class LlamaTokens:
    """Normalize either HF fast or tokenizers.Tokenizer to Llama 2 BOS behavior."""
    bos_token_id = 1

    def __init__(self, tok):
        self.tok = tok
        if self.encode('Question: test\nAnswer:') != [1, 894, 29901, 1243, 13, 22550, 29901]:
            raise ValueError('Unexpected Llama 2 tokenization')

    def encode(self, text, add_special_tokens=True):
        encoded = self.tok.encode(text, add_special_tokens=False)
        ids = encoded.ids if hasattr(encoded, 'ids') else list(encoded)
        return [self.bos_token_id] + ids if add_special_tokens else ids


def prepare(tokenizer):
    tok = LlamaTokens(tokenizer)
    path = REFERENCE / 'data_manifest.json'
    inputs = REFERENCE / 'private_inputs.jsonl'
    if sha256(path) != MANIFEST_SHA:
        raise ValueError('Stage 29 manifest mismatch')
    manifest = json.loads(path.read_text())
    if sha256(inputs) != manifest['private_inputs_sha256']:
        raise ValueError('Stage 29 input mismatch')
    rng = np.random.default_rng(SEED)
    chosen = {task: sorted(rng.choice(manifest['task_records'][task], N, replace=False).tolist())
              for task in (*TASKS, WIKI)}
    refs = {}
    with inputs.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row['sample'] in chosen[row['task']]:
                refs[row['task'], row['sample']] = row
    records = []
    for task, indices in chosen.items():
        name, split = ('wikitext', 'test') if task == WIKI else (task, 'validation')
        if sha256(DATA[name] / f'{name}-{split}.arrow') != manifest['dataset_sha256'][task]:
            raise ValueError(f'Dataset mismatch for {task}')
        dataset = read_dataset(name, split)
        if task == WIKI:
            windows = {(r['document'], r['offset']): r for r in wiki_windows(dataset, tok)}
        for i in indices:
            ref = refs[task, i]
            if task == WIKI:
                row = dict(windows[ref['document'], ref['offset']], sample=i)
            else:
                row = encode_full_question(task, dataset[i], i, tok)
            for key in ('document_sha256', 'gold', 'normalization_lengths'):
                if row[key] != ref[key]:
                    raise ValueError(f'Incorrect reference {task} {i} {key}')
            prompt = row['route_ids']
            for seq, n in zip(row['sequence_ids'], row['target_lengths'], strict=True):
                if not 0 < len(prompt) <= len(seq) - n or prompt != seq[:len(prompt)]:
                    raise ValueError(f'Routing prompt overlaps scored text or diverges at {task} {i}')
            records.append(row)
    return records


@contextmanager
def active_layers(model, skipped):
    saved = model.model.layers
    try:
        if skipped:
            model.model.layers = torch.nn.ModuleList(
                layer for i, layer in enumerate(saved) if i not in skipped)
        yield
    finally:
        model.model.layers = saved


def scores(model, inputs, skipped):
    values = []
    with active_layers(model, skipped):
        for x, n in inputs:
            hidden = model.model(input_ids=x[:, :-1], use_cache=False, return_dict=True).last_hidden_state
            logp = model.lm_head(hidden[:, -n:]).float().log_softmax(-1)
            values.append(logp.gather(-1, x[:, -n:, None]).double().sum())
    result = torch.stack(values).tolist()
    if not all(math.isfinite(v) for v in result):
        raise ValueError('Non-finite log likelihood')
    return result


def aggregate(rows, methods):
    summary = {}
    for method in methods:
        stats = {}
        for task in (*TASKS, WIKI):
            items = [r for r in rows if r['task'] == task]
            observed = np.array([metric_value(dict(task=task, **r['results'][method])) for r in items])
            routes = Counter(r['routes'][method] for r in items)
            values = {'count': len(items), 'route_counts': dict(sorted(routes.items()))}
            if task == WIKI:
                total = sum(r['results'][method]['scored_tokens'] for r in items)
                nll = float(observed.sum()) / total
                values.update(scored_tokens=total, nll_per_token=nll, conditional_ppl=math.exp(nll))
            else:
                values.update(metric='acc' if task == 'winogrande' else 'acc_norm',
                              correct=int(observed.sum()), accuracy=float(observed.mean()))
            stats[task] = values
        stats['mc_macro_accuracy'] = sum(stats[t]['accuracy'] for t in TASKS) / len(TASKS)
        summary[method] = stats
    return summary


@torch.inference_mode()
def evaluate(model, tokenizer, choose, masks, out):
    """choose([1,T,H] prompt embeddings) -> {name: mask index}. 'full' is automatic."""
    if model.training:
        raise ValueError('Call model.eval() before scoring')
    masks = [[operator.index(i) for i in path] for path in masks]
    depth = len(model.model.layers)
    for path in masks:
        if len(set(path)) != len(path) or not set(path) < set(range(depth)):
            raise ValueError('Skip indices must be unique and leave at least one active block')
    out = Path(out)
    private = out / 'private_stage54_llama_mc.jsonl'
    public = out / 'stage54_llama_mc.json'
    if public.exists() or private.exists():
        raise FileExistsError('Require a fresh evaluation output path')
    records = prepare(tokenizer)
    embed = model.get_input_embeddings()
    rows = []
    methods = None
    with private.open('x') as stream:
        for j, row in enumerate(records, 1):
            prompt = torch.tensor([row['route_ids']], device=embed.weight.device)
            routes = {k: operator.index(v) for k, v in choose(embed(prompt)).items()}
            if not routes or 'full' in routes or not all(0 <= v < len(masks) for v in routes.values()):
                raise ValueError('Invalid method name or route')
            routes['full'] = -1
            if methods is None:
                methods = sorted(routes)
            if sorted(routes) != methods:
                raise ValueError('Method names changed')
            inputs = [(torch.tensor([seq], device=embed.weight.device), n)
                      for seq, n in zip(row['sequence_ids'], row['target_lengths'], strict=True)]
            by_path = {v: scores(model, inputs, masks[v] if v != -1 else ())
                       for v in sorted(set(routes.values()))}
            item = {k: row[k] for k in ('task', 'sample', 'document_sha256', 'document', 'offset') if k in row}
            item.update(prompt_tokens=prompt.size(1), routes=routes, scores=by_path,
                        results={k: score_fields(row, by_path[v]) for k, v in routes.items()})
            rows.append(item)
            stream.write(json.dumps(item, allow_nan=False) + '\n')
            if j % 32 == 0:
                stream.flush()
                print(f'Stage54 MC/Wiki {j}/{len(records)} {row["task"]}', flush=True)
    report = {
        'program': Path(__file__).name, 'program_sha256': sha256(Path(__file__)),
        'checkpoint': Path(model.config._name_or_path).name or 'see external model manifest',
        'depth': depth, 'masks': masks, 'full_route_id': -1,
        'seed': SEED, 'per_task': N, 'sample_order': [*TASKS, WIKI],
        'stage29_manifest_sha256': MANIFEST_SHA, 'private_scores_sha256': sha256(private),
        'protocol': 'Previously reviewed benchmarks. One full prompt route per question. '
                    'WinoGrande uses preblank only. PIQA and HellaSwag normalize by option characters. '
                    'WikiText test uses the same document and numerical token offset as Stage 29 '
                    'but Llama tokenization changes boundaries. 128-token prefix including BOS '
                    'and up to 384 future targets. Conditional PPL only.',
        'methods': aggregate(rows, methods),
    }
    with public.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return report
