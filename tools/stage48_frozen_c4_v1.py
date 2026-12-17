"""Replicate frozen Stage19 K20 prompt routing on 1,536 new archival C4 lines.

Launch through run_with_resources_v2.py with three GPUs. Stage28 training
replay must succeed on every worker before new labels are computed. No fitting.
"""
import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.update(TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1",
                  HF_HUB_DISABLE_TELEMETRY="1", CUDA_CACHE_DISABLE="1")

import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from adaptive_choice_core_v3 import load_choice
from continuation_stability_core_v1 import digest, token_metrics
from full_context_core_v1 import prompt_embeddings
from full_context_data_v1 import Records
from full_context_experiment_v1 import read_lines, write
from horizontal_quality_v3 import pin_threads
from prompt_fixed_core_v1 import continuation_logits
from stage1_benchmark_v2 import sha256, stamp
from stage47_complete_bank_v1 import BANK, OLD, REF, ROOT, SEEDS, TRAIN, read, require, sources


RUNS = ROOT / "runs"
S14 = RUNS / "stage14_observation_windows_20261111_01"
S15 = RUNS / "stage15_depth_slot_recovery_v4_20261111_01"
S28 = RUNS / "stage28_window_supervision_20261113_01_main"
S1 = RUNS / "stage1_c4_20261103_02/data_manifest.json"
SNAPSHOT_SHA = "4be8103248c29e617b44e07b1644503ad6771ad4d639c0dc38be70fe8a1cc89b"
LENGTHS = [64, 128, 256, 512]
PER_LENGTH = 384
N = len(LENGTHS) * PER_LENGTH
SAMPLE_SEED = 480579
TOLERANCE = 1e-6
IDENTITY = ("sample", "prompt_length", "prompt_sha256", "extended_sequence_sha256")


def provenance():
    # Stage47 checks Stage29 provenance and the six frozen Stage19 checkpoints.
    # Its historical task file digests are included. No task scores guide sampling.
    hashes = sources()
    manifest_path = OLD / "preservation_before.json"
    require(sha256(manifest_path) == SNAPSHOT_SHA, "Stage29 manifest drift")
    hashes[str(manifest_path)] = SNAPSHOT_SHA
    snapshot = read(manifest_path)

    def track(path, expected=None):
        path = str(path)
        current = sha256(path)
        if expected is not None:
            require(current == expected, f"Digest mismatch for {path}")
        require(hashes.setdefault(path, current) == current, "Input changed during preflight")

    old = read(S28 / "protocol.json")
    data_path = Path(old["data_run"])
    model = Path(old["model"])
    data_source = data_path / "data_manifest.json"
    files = [S1, data_source, Path(read(data_source)["source_manifest"]),
             S14 / "input_manifest.json", S14 / "private_inputs.jsonl",
             S15 / "input_manifest.json", S15 / "private_fresh_inputs.jsonl",
             RUNS / "stage15_depth_slot_recovery_20261111_01/private_fresh_inputs.jsonl",
             S28 / "protocol.json", S28 / "verification.json", Path(old["input_file"]),
             REF / "protocol.json"]
    for rank in range(4):
        files += [S28 / f"private_labels_{rank:03d}.jsonl", S28 / f"labels_worker_{rank:03d}.json"]
    for path in files:
        track(path, snapshot[str(path)])
    for source, expected in old["source_sha256"].items():
        track(ROOT / "tools" / source, expected)
    for path, expected in old["evidence_sha256"].items():
        if Path(path).parent == model or path == read(data_source)["corpus"]:
            track(path, expected)
    for path in [Path(__file__), ROOT / "tools/full_context_data_v1.py",
                 ROOT / "tools/horizontal_quality_v3.py", ROOT / "tools/stage1_benchmark_v2.py"]:
        track(path)
    for name in ("tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt"):
        track(model / name)
    data = Records(data_path)
    for name, expected in data.manifest["arrays_sha256"].items():
        track(data_path / name, expected)
    require(old["model"] == read(OLD / "protocol.json")["model"] and
            old["old_run"] == str(REF) and not old["probe"] and
            read(S28 / "verification.json")["passed"], "Stage28 mismatch")
    require(hashes[old["input_file"]] == old["input_file_sha256"] and
            hashes[data.manifest["corpus"]] == data.manifest["corpus_sha256"] and
            hashes[data.manifest["source_manifest"]] == data.manifest["source_manifest_sha256"],
            "Input provenance")
    masks = [r["skips"] for r in read(BANK)["routes"]]
    require(len(set(map(tuple, masks))) == 8 and all(len(set(m)) == len(m) == 20
            and min(m) >= 2 and max(m) < 40 for m in masks), "K20 masks")
    return hashes, data, old


def historic_keys(data):
    # Stage13 includes the historical test *identities* for exclusion only.
    # The Stage14 probe used Stage13 prefixes. Stage15 probes had no fresh rows.
    docs, leads, prefixes = set(), set(), set()
    for row in data.rows:
        ids, p = data[row["sample"]]
        require(p >= 64, "Stage13 prefix too short")
        docs.add(row["record_sha256"])
        leads.add(row["record_lead_sha256"])
        prefixes.add(digest(ids[:64]))
    require(len(data.rows) == 1032, "Stage13 population")
    require(sha256(S15 / "private_fresh_inputs.jsonl") == sha256(
        RUNS / "stage15_depth_slot_recovery_20261111_01/private_fresh_inputs.jsonl"),
        "Stage15 source versions differ")
    for path, expected in ((S14 / "private_inputs.jsonl", 320), (S15 / "private_fresh_inputs.jsonl", 128)):
        rows = read_lines(path)
        require(len(rows) == expected, "Stage14/15 population")
        for row in rows:
            require(digest(row["ids"]) == row["ids_sha256"], "Prior token hash")
            docs.add(row["document_sha256"])
            leads.add(row["lead_sha256"])
            prefixes.add(digest(row["ids"][:64]))
    return docs, leads, prefixes


def sample_inputs(out, data, model):
    from transformers import AutoTokenizer
    corpus = Path(data.manifest["corpus"])
    size = corpus.stat().st_size
    lo, hi = (size * 92 + 99) // 100, size * 948 // 1000
    regions = sorted(set((r["source_region_start_byte"], r["source_region_end_byte"])
                         for r in read(S1)["samples"]))
    require([list(x) for x in regions] == read(data.manifest["source_manifest"])["excluded_stage1_byte_regions"]
            and all(end <= lo or begin >= hi for begin, end in regions), "Stage1 overlap")
    require(max(r["source_end_byte"] for r in data.rows) <= lo and
            hi <= read(S14 / "input_manifest.json")["region_start"] and
            hi <= size * 95 // 100, "Historical byte overlap")
    docs, leads, prefixes = historic_keys(data)
    tokenizer = AutoTokenizer.from_pretrained(model, use_fast=True, local_files_only=True)
    slow = AutoTokenizer.from_pretrained(model, use_fast=False, local_files_only=True)
    require(tokenizer.is_fast and not slow.is_fast and
            tokenizer.bos_token_id == slow.bos_token_id == 2, "Unexpected OPT tokenizer")
    rng = np.random.default_rng(SAMPLE_SEED)
    rows, offsets, rejected = [], [], Counter()
    with corpus.open("rb") as stream:
        stream.seek(lo - 1)
        stream.readline()  # Includes an exact line boundary at lo.
        while stream.tell() < hi:
            begin = stream.tell()
            raw = stream.readline()
            if not raw or stream.tell() > hi:
                break
            offsets.append(begin)
        rng.shuffle(offsets)
        pending = iter(offsets)
        for p in reversed(LENGTHS):
            count = 0
            for begin in pending:
                stream.seek(begin)
                raw = stream.readline()
                end = stream.tell()
                require(lo <= begin < end <= hi, "Invalid byte range")
                text = raw.decode("utf-8").strip()
                normalized = " ".join(text.split())
                doc = hashlib.sha256(normalized.encode()).hexdigest()
                lead = hashlib.sha256(" ".join(normalized.casefold().split()[:32]).encode()).hexdigest()
                if doc in docs or lead in leads:
                    rejected["duplicate_document_or_lead"] += 1
                    continue
                kwargs = dict(add_special_tokens=False, truncation=True, max_length=p + 127)
                content = tokenizer.encode(text, **kwargs)
                if len(content) != p + 127:
                    rejected[f"short_for_{p}"] += 1
                    continue
                ids = [tokenizer.bos_token_id] + content
                prefix = digest(ids[:64])
                if prefix in prefixes:
                    rejected["duplicate_token_prefix"] += 1
                    continue
                require(content == slow.encode(text, **kwargs), "Tokenizer disagreement")
                docs.add(doc)
                leads.add(lead)
                prefixes.add(prefix)
                rows.append(dict(sample=len(rows), prompt_length=p, ids=ids,
                                 document_sha256=doc, lead_sha256=lead, prefix64_sha256=prefix,
                                 source_start_byte=begin, source_end_byte=end,
                                 source_raw_sha256=hashlib.sha256(raw).hexdigest(),
                                 prompt_sha256=digest(ids[:p]), extended_sequence_sha256=digest(ids)))
                count += 1
                if count == PER_LENGTH:
                    break
            require(count == PER_LENGTH, f"Insufficient distinct lines for p={p}")
            stamp("stage48_length_ready", prompt_length=p, count=count)
    with (out / "private_inputs.jsonl").open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    return dict(seed=SAMPLE_SEED, corpus=str(corpus), corpus_sha256=data.manifest["corpus_sha256"],
                region_start=lo, region_end_exclusive=hi, full_lines=len(offsets),
                stage1_excluded_regions=regions, rejected=dict(rejected), documents=len(rows),
                per_length=PER_LENGTH, slow_tokenizer_exact=len(rows),
                allocation="Single permutation of complete lines, longest length first, no replacement. BOS included.",
                dedup="Normalized line, first 32 casefold words, first 64 tokens including BOS against Stage13/14/15 and new sample.",
                scope="One archive. Exact filters do not rule out near duplicates or unknown pretraining overlap.")


def probes(old, data):
    inputs = {r["sample"]: r for r in read_lines(old["input_file"])}
    require(set(inputs) == set(old["ids"]) <= set(read(REF / "protocol.json")["train_ids"]),
            "Probes must be training documents")
    labels = {}
    for rank in range(4):
        path = S28 / f"private_labels_{rank:03d}.jsonl"
        receipt = read(S28 / f"labels_worker_{rank:03d}.json")
        require(receipt["passed"] and receipt["labels_sha256"] == sha256(path), "Replay shard drift")
        for row in read_lines(path):
            require(row["sample"] not in labels, "Repeated replay ID")
            labels[row["sample"]] = row
    require(set(labels) == set(inputs), "Replay coverage")
    pairs = []
    for p in (64, 512):
        ids = sorted(i for i, row in inputs.items() if row["prompt_length"] == p)[:3]
        require(len(ids) == 3, "Missing Stage28 fixtures")
        for i in ids:
            row = inputs[i]
            require(data.rows[i]["split"] == "train" and
                    all(row[k] == labels[i][k] for k in IDENTITY), "Probe identity")
            pairs.append((row, labels[i]))
    return pairs


def score(model, routers, masks, device, row):
    p = row["prompt_length"]
    require(len(row["ids"]) == p + 128 and digest(row["ids"][:p]) == row["prompt_sha256"]
            and digest(row["ids"]) == row["extended_sequence_sha256"], "Token identity")
    # No future tokens on the device before all three route decisions are fixed.
    prompt = torch.tensor([row["ids"][:p]], device=device, dtype=torch.long)
    emb = prompt_embeddings(model, prompt)
    require(emb.shape == (1, p, 5120), "Full prompt required")
    routing = torch.cat([router(emb) for router in routers], dim=0)
    require(routing.shape == (3, 8) and torch.isfinite(routing).all(), "Router output")
    choices = routing.argmin(-1).tolist()
    ids = torch.tensor([row["ids"]], device=device, dtype=torch.long)
    teacher = continuation_logits(model, ids, p, []).log_softmax(-1)
    # Identical Stage28 precision, LM head shape, and reduction order.
    metrics = [token_metrics(continuation_logits(model, ids, p, mask), teacher, ids[:, p:])
               for mask in masks]
    result = {k: row[k] for k in IDENTITY}
    result["choices"] = choices
    for j, key in enumerate(("kl", "nll")):
        tokens = torch.stack([m[j] for m in metrics], 1)
        require(tokens.shape == (128, 8) and torch.isfinite(tokens).all(), "Invalid metrics")
        result[key] = tokens.reshape(4, 32, 8).mean(1).double().tolist()
    return result


def worker(rank, out, pairs, gate):
    from transformers import AutoModelForCausalLM
    cpus = list(map(int, os.environ["NEUROBYPASS_CPU_IDS"].split(",")))[rank*10:(rank+1)*10]
    pin_threads(cpus)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(rank)
    device = f"cuda:{rank}"
    cfg = read(out / "protocol.json")
    masks = [r["skips"] for r in read(BANK)["routes"]]
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], local_files_only=True,
        torch_dtype=torch.float16, attn_implementation="sdpa").eval().requires_grad_(False).to(device)
    require(len(model.model.decoder.layers) == 40, "Expected OPT-13B")
    routers = [load_choice(read(TRAIN / f"k20_b08_prompt_s{s}_fit.json")["best"]["path"], device)
               for s in SEEDS]
    with torch.inference_mode():
        errors = []
        for row, expected in pairs[rank::3]:
            measured = score(model, routers, masks, device, row)
            for key in ("kl", "nll"):
                error = float(np.max(np.abs(np.asarray(measured[key]) - expected[key])))
                require(error <= TOLERANCE, f"Stage28 {key} replay error {error}")
                errors.append(error)
        stamp("stage48_replay_passed", rank=rank, max_error=max(errors))
        gate.wait(timeout=900)
        inputs = out / "private_inputs.jsonl"
        require(sha256(inputs) == cfg["input_sha256"], "C4 input drift")
        jobs = read_lines(inputs)[rank::3]
        path = out / f"private_labels_{rank:03d}.jsonl"
        started = time.monotonic()
        with path.open("x") as stream:
            for count, row in enumerate(jobs, 1):
                require(row["sample"] == rank + (count - 1) * 3, "Input order")
                result = score(model, routers, masks, device, row)
                stream.write(json.dumps(result, allow_nan=False) + "\n")
                if count % 32 == 0 or count == len(jobs):
                    stream.flush()
                    stamp("stage48_scoring", rank=rank, count=count, total=len(jobs),
                          elapsed_seconds=round(time.monotonic() - started, 2))
    torch.cuda.synchronize()
    require(len(jobs) * 3 == N and set(os.sched_getaffinity(0)) == set(cpus), "Worker coverage or affinity")
    write(out / f"worker_{rank:03d}.json", dict(passed=True, rank=rank, count=len(jobs),
          cpu_ids=cpus, gpu=torch.cuda.get_device_name(rank), torch=str(torch.__version__),
          replay_count=len(errors) // 2, replay_max_error=max(errors), labels_sha256=sha256(path)))


def main():
    out = Path(os.environ["NEUROBYPASS_RUN_DIR"]).resolve()
    cpus = list(map(int, os.environ["NEUROBYPASS_CPU_IDS"].split(",")))
    require(os.environ["NEUROBYPASS_GPU_COUNT"] == "3" and len(cpus) == 32 and
            set(cpus) == set(os.sched_getaffinity(0)) and len(set(cpus)) == 32,
            "Use the resource launcher with 3 GPUs and 32 CPU cores")
    pin_threads(cpus[30:])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    stamp("stage48_source_preflight")
    hashes, data, old = provenance()
    pairs = probes(old, data)
    sampling = sample_inputs(out, data, old["model"])
    input_sha = sha256(out / "private_inputs.jsonl")
    protocol = dict(stage=48, model=old["model"], seeds=SEEDS, k=20, records=N,
                    lengths=LENGTHS, continuation_tokens=128, window_tokens=32,
                    source_sha256=hashes, input_sha256=input_sha, sampling=sampling,
                    bank_sha256=hashes[str(BANK)], checkpoints=read(REF / "protocol.json")["old_checkpoints"],
                    controls="Index 0 TRAIN256 and constant, index 1 TRAIN800",
                    replay=dict(stage=28, training_documents=len(pairs), tolerance=TOLERANCE),
                    primary="First 32 continuation tokens, expected within-length shuffled KL minus prompt KL, averaged over three frozen seeds and all documents.",
                    secondary="Matched comparisons for later96 and all128, NLL, fixed controls and future-aware bank optimum.",
                    execution="One full-prompt route per frozen seed, reused across all four windows. All eight masks scored by teacher forcing for counterfactual analysis. No timing claims.")
    write(out / "protocol.json", protocol)
    gate = torch.multiprocessing.get_context("spawn").Barrier(3)
    torch.multiprocessing.spawn(worker, args=(out, pairs, gate), nprocs=3, join=True)
    label_hashes = {}
    for rank in range(3):
        path = out / f"private_labels_{rank:03d}.jsonl"
        receipt = read(out / f"worker_{rank:03d}.json")
        require(receipt["passed"] and receipt["count"] == N // 3 and
                receipt["labels_sha256"] == sha256(path) and receipt["replay_count"] == 2,
                "Worker receipt mismatch")
        label_hashes[path.name] = receipt["labels_sha256"]
    require(sha256(out / "private_inputs.jsonl") == input_sha and
            all(sha256(p) == h for p, h in hashes.items()), "Source drift")
    write(out / "done.json", dict(passed=True, records=N, source_hashes_preserved=True,
          labels_sha256=label_hashes, input_sha256=input_sha, protocol_sha256=sha256(out / "protocol.json")))
    stamp("stage48_complete", records=N)


if __name__ == "__main__":
    main()
