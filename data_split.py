#!/usr/bin/env python3
"""
Shared, problem-disjoint data loading + splitting for the mutation classifiers.

Previously each train_*.py script built a flat list of (text, label) records
and did `random.shuffle(all_records)` then sliced by index. Since every source
problem contributes 1 CLEAN description + up to 3 near-identical LV/SF/US
mutants, that shuffle could (and did) place siblings of the same problem in
both train and val -> near-duplicate leakage, which also undermined RQ3
("unseen" CLEAN items whose mutated siblings were already seen in training).

This module groups records by task_id so all siblings of one problem land in
the same split, and stratifies by a difficulty bucket so difficulty/length
composition stays balanced between train and val despite the grouping.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

LABEL2ID = {"LV": 0, "SF": 1, "US": 2, "CLEAN": 3}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

MUTATION_FILES = [
    ("mutations/humanEval_lv_with_tests.jsonl",     "LV", "humaneval"),
    ("mutations/humanEval_SF_with_tests.jsonl",     "SF", "humaneval"),
    ("mutations/HumanEval_US_with_tests.jsonl",     "US", "humaneval"),
    ("mutations/mbpp_LV_with_tests.jsonl",          "LV", "mbpp"),
    ("mutations/mbpp_SF_with_tests.jsonl",          "SF", "mbpp"),
    ("mutations/mbpp_US_with_tests.jsonl",          "US", "mbpp"),
    ("mutations/livecodebench_LV_with_tests.jsonl", "LV", "livecodebench"),
    ("mutations/livecodebench_SF_with_tests.jsonl", "SF", "livecodebench"),
    ("mutations/livecodebench_US_with_tests.jsonl", "US", "livecodebench"),
]

CLEAN_FILES = [
    ("datasets/humanEval/HumanEval.jsonl",                "prompt", "humaneval"),
    ("datasets/mbpp/mbpp.jsonl",                          "text",   "mbpp"),
    ("datasets/livecodebench/livecodebench_public.jsonl", "prompt", "livecodebench"),
]

# Field holding a reference solution, used only to build a length-tercile
# difficulty *proxy* for benchmarks that ship no difficulty rating.
SOLUTION_FIELD = {"humaneval": "canonical_solution", "mbpp": "code", "livecodebench": None}


def _length_bucket(rank_fraction: float) -> str:
    if rank_fraction < 1 / 3:
        return "short"
    if rank_fraction < 2 / 3:
        return "medium"
    return "long"


def load_all_data_grouped(data_dir: str) -> List[Dict[str, Any]]:
    """
    One dict per record: text, label, task_id, dataset, group_key, difficulty.

    difficulty:
      - livecodebench -> native easy/medium/hard from the dataset
      - humaneval/mbpp -> within-dataset canonical-solution length tercile
        (short/medium/long) — a length-matched proxy, since neither benchmark
        ships a difficulty rating.
    """
    data_dir = Path(data_dir)
    records: List[Dict[str, Any]] = []
    clean_by_dataset: Dict[str, List[Dict[str, Any]]] = {}

    # (dataset, original_text) -> group_key. Grouping on the description text
    # itself (not just task_id) matters: a handful of MBPP task_ids carry an
    # exact-duplicate prompt under a different id (see check_duplicate_originals.py).
    # Keying on task_id alone would let those exact duplicates land on opposite
    # sides of the split; keying on text merges them into one group.
    text_to_group: Dict[Tuple[str, str], str] = {}
    dupe_originals = 0

    for rel_path, field, dataset in CLEAN_FILES:
        path = data_dir / rel_path
        if not path.exists():
            print(f"  {path.name}: not found, skipping")
            continue
        items = []
        sol_field = SOLUTION_FIELD[dataset]
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                text = obj.get(field, "").strip()
                if not text:
                    continue
                task_id = str(obj.get("task_id", ""))
                key = (dataset, text)
                if key in text_to_group:
                    dupe_originals += 1
                    group_key = text_to_group[key]
                else:
                    group_key = f"{dataset}::{task_id}"
                    text_to_group[key] = group_key
                items.append({
                    "text": text,
                    "label": LABEL2ID["CLEAN"],
                    "task_id": task_id,
                    "dataset": dataset,
                    "group_key": group_key,
                    "difficulty": obj.get("difficulty"),
                    "_solution_len": len((obj.get(sol_field) or "")) if sol_field else None,
                })
        print(f"  {path.name}: {len(items):5d} CLEAN")
        clean_by_dataset[dataset] = items
        records.extend(items)

    if dupe_originals:
        print(f"  NOTE: {dupe_originals} original description(s) are exact duplicates "
              f"of another task_id's description (same dataset) — merged into one group.")

    # Length-tercile difficulty proxy, computed per dataset from CLEAN items only.
    task_difficulty: Dict[str, str] = {}
    for dataset, items in clean_by_dataset.items():
        if dataset == "livecodebench":
            for it in items:
                task_difficulty[it["group_key"]] = it["difficulty"] or "unknown"
        else:
            lengths = [it["_solution_len"] for it in items]
            order = np.argsort(lengths)
            n = len(items)
            for rank, idx in enumerate(order):
                bucket = _length_bucket(rank / n) if n else "unknown"
                items[idx]["difficulty"] = bucket
                task_difficulty[items[idx]["group_key"]] = bucket
    for it in records:
        it.pop("_solution_len", None)

    unmatched_originals = 0
    for rel_path, label, dataset in MUTATION_FILES:
        path = data_dir / rel_path
        if not path.exists():
            print(f"  {path.name}: not found, skipping")
            continue
        n = 0
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if not obj.get("applicable", True):
                    continue
                text = obj.get("mutated_prompt", "").strip()
                if not text:
                    continue
                task_id = str(obj.get("task_id", ""))
                original_text = obj.get("original_prompt", "").strip()
                group_key = text_to_group.get((dataset, original_text))
                if group_key is None:
                    # Original text didn't match any loaded CLEAN record exactly
                    # (e.g. whitespace drift) — fall back to task_id so the record
                    # still gets a group, but flag it since it means this mutant
                    # isn't guaranteed disjoint from its own original.
                    unmatched_originals += 1
                    group_key = f"{dataset}::{task_id}"
                records.append({
                    "text": text,
                    "label": LABEL2ID[label],
                    "task_id": task_id,
                    "dataset": dataset,
                    "group_key": group_key,
                    "difficulty": task_difficulty.get(group_key, "unknown"),
                })
                n += 1
        print(f"  {path.name}: {n:5d} {label}")

    if unmatched_originals:
        print(f"  WARNING: {unmatched_originals} mutant record(s) had an original_prompt "
              f"that didn't exactly match any loaded CLEAN text — grouped by task_id "
              f"as a fallback; verify these aren't silently leaking.")

    return records


def problem_disjoint_split(
    records: List[Dict[str, Any]], val_split: float, seed: int
) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]], np.ndarray, np.ndarray]:
    """
    Group-disjoint train/val split, stratified by dataset+difficulty so
    composition stays close to the full pool while guaranteeing no source
    problem's records (including exact-duplicate originals under a different
    task_id) are split across train and val.

    Returns (train_records, val_records, train_idx, val_idx), where the
    records are (text, label) tuples and the idx arrays index into `records`
    so callers can recover task_id/dataset/difficulty metadata if needed.
    """
    groups = np.array([r["group_key"] for r in records])
    strat_key = np.array([f"{r['dataset']}::{r['difficulty']}" for r in records])

    n_splits = min(20, max(2, round(1 / val_split)))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, val_idx = next(sgkf.split(np.zeros(len(records)), strat_key, groups))

    train_groups = set(groups[train_idx])
    val_groups = set(groups[val_idx])
    assert train_groups.isdisjoint(val_groups), "group leakage in split!"

    train_records = [(records[i]["text"], records[i]["label"]) for i in train_idx]
    val_records = [(records[i]["text"], records[i]["label"]) for i in val_idx]
    return train_records, val_records, train_idx, val_idx


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Sanity-check the problem-disjoint split.")
    parser.add_argument("--data_dir", default=".")
    parser.add_argument("--val_split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("Loading data...")
    records = load_all_data_grouped(args.data_dir)
    print(f"Total: {len(records)} records, {len(set(r['group_key'] for r in records))} unique problems\n")

    train_records, val_records, train_idx, val_idx = problem_disjoint_split(
        records, args.val_split, args.seed
    )
    print(f"Train: {len(train_records)}  Val: {len(val_records)}")

    for name, idx in [("Train", train_idx), ("Val", val_idx)]:
        counts = {k: 0 for k in LABEL2ID}
        for i in idx:
            counts[ID2LABEL[records[i]["label"]]] += 1
        print(f"  {name} class counts: " + "  ".join(f"{k}={v}" for k, v in counts.items()))

    for name, idx in [("Train", train_idx), ("Val", val_idx)]:
        buckets: Dict[str, int] = {}
        for i in idx:
            k = f"{records[i]['dataset']}:{records[i]['difficulty']}"
            buckets[k] = buckets.get(k, 0) + 1
        print(f"  {name} difficulty buckets: {buckets}")
