"""Decompose historical C4 K20 prompt-routing gains without rerunning models.

Run with --out NEW.json. Output contains aggregates and source digests only.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
S18 = ROOT / "runs/stage18_deep_swap_pilot_20261112_01_main_k20"
S19 = ROOT / "runs/stage19_parallel_20261112_03_codebook"
S20 = ROOT / "runs/stage20_codebook_refine_20261112_02_main"
MANIFEST = ROOT / "runs/stage29_literature_20261113_01_main/preservation_before.json"
MANIFEST_HASH = "4be8103248c29e617b44e07b1644503ad6771ad4d639c0dc38be70fe8a1cc89b"
SEEDS = [579, 580, 581]
BOOT, PERMS, RNG = 5000, 9999, 470579


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def historical_inputs():
    check(digest(MANIFEST) == MANIFEST_HASH, "Stage29 provenance manifest changed")
    original = json.loads(MANIFEST.read_text())
    evidence = {}

    def read(path):
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        check(original[str(path)] == sha, f"Changed evidence {path}")
        evidence[str(path.relative_to(ROOT))] = sha
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in raw.splitlines()]
        return json.loads(raw)

    old, new = [read(run / "protocol.json") for run in (S19, S20)]
    for run in (S19, S20):
        check(read(run / "verification.json")["passed"], f"Unverified source {run}")
    train, expanded = old["train_ids"], new["train_ids"]
    dev, selection = old["validation_ids"], old["selection_ids"]
    check(len(set(train)) == len(train) == 256 and len(set(expanded)) == len(expanded) == 800
          and set(train) < set(expanded) and train == new["old_train_ids"], "Training identities")
    check(len(set(dev)) == len(dev) == 100 and len(set(selection)) == len(selection) == 32
          and set(selection) < set(dev) and not set(expanded).intersection(dev)
          and new["selection_ids"] == selection and new["validation_ids"] == dev
          and old["seeds"] == new["seeds"] == SEEDS, "Development split or seed mismatch")

    bank = read(S19 / "k20_b08_bank.json")
    check(bank == read(S20 / "candidate_bank.json") and bank["k"] == 20
          and new["bank_sha256"] == digest(S19 / "k20_b08_bank.json"), "K20 bank mismatch")
    full_bank = read(S18 / "candidate_bank.json")
    check(digest(S18 / "candidate_bank.json") == bank["source_bank_sha256"], "Source bank")
    columns = [r["source_route"] for r in bank["routes"]]
    masks = [r["skips"] for r in bank["routes"]]
    check(len(set(map(tuple, masks))) == len(masks) == 8 and all(
        len(set(m)) == 20 and m == full_bank["routes"][j]["skips"]
        for m, j in zip(masks, columns)), "Mask identity")

    # Rebuild the original TRAIN256 greedy bank from every Stage18 candidate.
    raw = {}
    for rank in range(4):
        for r in read(S18 / f"private_labels_{rank:03d}.jsonl"):
            i = r["sample"]
            check(i not in raw and r["split"] == ("train" if i in train else "validation"),
                  "Repeated or misassigned source label")
            raw[i] = r
    check(set(raw) == set(train + dev), "Incomplete source labels")
    fit = np.asarray([raw[i]["kl"] for i in train])
    best = np.full(len(train), np.inf)
    for j in columns:
        costs = np.minimum(best[:, None], fit).mean(axis=0)
        check(j == int(costs.argmin()), "Greedy bank reconstruction")
        best = np.minimum(best, fit[:, j])

    table = read(S19 / "private_costs.json")["k20_b08"]
    labels = {}
    for rank in range(6):
        for r in read(S20 / f"private_labels_{rank:03d}.jsonl"):
            i = r["sample"]
            check(i not in labels and r["reused"] == (i in raw), "Duplicate or mismatched label")
            labels[i] = r["kl"]
            if i in raw:
                check(r["sequence_sha256"] == raw[i]["sequence_sha256"]
                      and labels[i] == table[str(i)] == [raw[i]["kl"][j] for j in columns],
                      "Stage18/19/20 KL mismatch")
    check(set(labels) == set(expanded + dev) and np.isfinite(list(labels.values())).all(),
          "Incomplete or invalid label matrix")
    means = np.asarray([labels[i] for i in expanded]).mean(0)
    controls = read(S20 / "static_controls.json")
    check(bank["train_best_index"] == 0 and controls["best_route"] == int(means.argmin()) == 1
          and np.allclose(means, controls["training_mean_kl"], atol=1e-12, rtol=0),
          "Static controls mismatch")

    checkpoints = {}
    for seed in SEEDS:
        for arm in ("prompt", "constant"):
            cp = read(S19 / f"k20_b08_{arm}_s{seed}_fit.json")["best"]
            check(digest(Path(cp["path"])) == cp["sha256"], "Checkpoint digest")
            if arm == "prompt":
                check(cp == new["old_checkpoints"][str(seed)], "Stage20 checkpoint mismatch")
            else:
                check(cp["epoch"] == 0, "Unexpected constant epoch")
            checkpoints[f"{arm}_{seed}"] = {k: cp[k] for k in ("sha256", "epoch")}

    observed, errors = {}, []
    for rank in range(3):
        for row in read(S19 / f"private_quality_{rank:03d}.jsonl"):
            if row["task"] != "c4_development" or row["bank_name"] != "k20_b08":
                continue
            i, j, arm = row["source_sample"], row["route_index"], row["policy"]
            key = i, arm, row["seed"]
            check(i in dev and key not in observed and 0 <= j < 8 and row["skips"] == masks[j]
                  and row["scored_tokens"] == 32 and row["prompt_tokens"] == raw[i]["prompt_tokens"],
                  "Stage19 quality identity")
            errors.append(abs(row["kl"] - labels[i][j]))
            observed[key] = row
    for i in dev:
        check(observed[i, "fixed_best", None]["route_index"] == 0 and all(
            observed[i, "constant", s]["route_index"] == 0 for s in SEEDS), "Control route")
    check(len(observed) == 700 and np.max(errors) < 1e-6, "Stage19 KL replay")
    seen = set()
    for rank in range(6):
        for row in read(S20 / f"private_quality_{rank:03d}.jsonl"):
            if row["policy"] != "old256_prompt":
                continue
            key = row["source_sample"], "prompt", row["seed"]
            ref = observed[key]
            check(key not in seen and all(row[k] == ref[k] for k in ("sample", "route_index", "skips"))
                  and abs(row["kl"] - ref["kl"]) < 1e-6, "Stage20 prompt replay")
            seen.add(key)
    check(len(seen) == 300, "Incomplete Stage20 prompt replay")

    def subset(ids):
        return (np.asarray([labels[i] for i in ids]),
                np.asarray([[observed[i, "prompt", s]["route_index"] for s in SEEDS] for i in ids]))

    verification = dict(stage29_manifest_sha256=MANIFEST_HASH, inputs_sha256=evidence,
                        checkpoints=checkpoints, stage19_kl_rows=len(errors),
                        max_absolute_kl_error=max(errors), stage20_prompt_replay_rows=len(seen),
                        train256_greedy_bank_rebuilt=True, constant_equals_route0_on_dev=True)
    return subset([i for i in dev if i not in selection]), subset(selection), verification


def decompose(kl, routes, rng):
    """All seeds share each paired document draw. Permutation means are exact."""
    n = len(kl)
    chosen = kl[np.arange(n)[:, None], routes]
    indicator = np.eye(8)[routes]

    def estimates(weights):
        fixed = weights @ kl
        dynamic = weights @ chosen
        frequency = (weights @ indicator.reshape(n, -1)).reshape(-1, len(SEEDS), 8)
        shuffle = (frequency * fixed[:, None, :]).sum(axis=2)
        stats = {"dynamic_kl": dynamic, "expected_shuffle_kl": shuffle,
                 "total_gain_vs_static256": fixed[:, :1] - dynamic,
                 "route_preference_gain": fixed[:, :1] - shuffle,
                 "prompt_matching_gain": shuffle - dynamic,
                 "gain_vs_static800": fixed[:, 1:2] - dynamic,
                 "gap_to_oracle": dynamic - (weights @ kl.min(1))[:, None]}
        check(np.allclose(stats["total_gain_vs_static256"],
                          stats["route_preference_gain"] + stats["prompt_matching_gain"]),
              "Decomposition identity failed")
        return {k: np.column_stack((v, v.mean(axis=1))) for k, v in stats.items()}

    point = estimates(np.full((1, n), 1. / n))
    draws = rng.multinomial(n, np.full(n, 1. / n), size=BOOT) / n
    bounds = {k: np.quantile(v, [.025, .975], axis=0) for k, v in estimates(draws).items()}

    def summary(j):
        return {k: {"estimate": float(v[0, j]), "ci95": bounds[k][:, j].tolist()}
                for k, v in point.items()}

    # Shuffle the three choices jointly to preserve their correlation.
    tail = 0
    for _ in range(PERMS):
        shuffled = kl[np.arange(n)[:, None], routes[rng.permutation(n)]]
        tail += int(shuffled.mean() <= chosen.mean() + 1e-12)
    return {
        "documents": n, "fixed_kl_by_index": kl.mean(0).tolist(),
        "static256_kl": float(kl[:, 0].mean()), "static800_kl": float(kl[:, 1].mean()),
        "future_known_oracle_kl": float(kl.min(1).mean()),
        "mean_across_seeds": summary(-1),
        "per_seed": [{"seed": s, "route_counts": indicator[:, j].sum(0).astype(int).tolist(),
                      **summary(j)} for j, s in enumerate(SEEDS)],
        "prompt_matching_permutation_p_one_sided": (1 + tail) / (PERMS + 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    check(out.suffix == ".json" and not out.exists(), "Expected an unused .json path")
    other, selection, verified = historical_inputs()
    rng = np.random.default_rng(RNG)
    aggregate = {
        "program": Path(__file__).name, "program_sha256": digest(Path(__file__)),
        "scope": "Historical OPT-13B C4 development, K20 bank8, 32 future-token KL. "
                 "Selection32 chose epochs. Other68 was previously reviewed. No new inference.",
        "estimand": "Lower KL is better. Total gain = static256 - dynamic. Preference = "
                    "static256 - expected random reassignment. Matching = expected random "
                    "reassignment - dynamic. Oracle takes the lowest KL per document.",
        "uncertainty": "Paired document percentile bootstrap within each subset with frequencies "
                       "recomputed on every draw. Fixed checkpoints. Joint seed permutation "
                       "within subset, lower KL tail. Exploratory, no multiplicity correction.",
        "bootstrap_draws": BOOT, "permutations": PERMS, "rng_seed": RNG,
        "other68": decompose(*other, rng), "selection32": decompose(*selection, rng),
        "verification": verified,
    }
    data = json.dumps(aggregate, ensure_ascii=False, allow_nan=False, indent=2)
    with out.open("x", encoding="utf-8") as stream:
        stream.write(data + "\n")
    for cohort in ("other68", "selection32"):
        print(cohort, json.dumps(aggregate[cohort]["mean_across_seeds"]))


if __name__ == "__main__":
    main()
