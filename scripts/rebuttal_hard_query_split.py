#!/usr/bin/env python3
"""Post-process saved distmats into hard/easy query diagnostics.

The split is defined by a visual fallback condition, usually ``alpha0``.  We
then evaluate other conditions on the identical query subsets.  For PRCC and
SYSU-MM01, the script follows the repository's deterministic 10-trial gallery
sampling so the diagnostic remains close to the official protocol.
"""

import argparse
import csv
import math
import random
from pathlib import Path

import numpy as np


DATASET_ALIASES = {
    "sysu": "sysumm01",
    "cuhk03": "dslr_cuhk03",
    "occ_duke": "occluded_duke",
}


def load_npz(path):
    data = np.load(path, allow_pickle=True)
    return {
        "distmat": data["distmat"],
        "q_pids": data["q_pids"],
        "g_pids": data["g_pids"],
        "q_camids": data["q_camids"],
        "g_camids": data["g_camids"],
    }


def per_query_market(distmat, q_pids, g_pids, q_camids, g_camids):
    indices = np.argsort(distmat, axis=1)
    ap = np.full(len(q_pids), np.nan, dtype=np.float64)
    rank1 = np.full(len(q_pids), np.nan, dtype=np.float64)

    for q_idx, (q_pid, q_camid) in enumerate(zip(q_pids, q_camids)):
        order = indices[q_idx]
        remove = (g_pids[order] == q_pid) & (g_camids[order] == q_camid)
        keep = np.invert(remove)
        matches = (g_pids[order] == q_pid).astype(np.int32)[keep]
        if not np.any(matches):
            continue
        rank1[q_idx] = float(matches[0])
        num_rel = matches.sum()
        cmc = matches.cumsum()
        precision = cmc / (np.arange(len(matches)) + 1.0)
        ap[q_idx] = float((precision * matches).sum() / num_rel)
    return ap, rank1


def build_prcc_trials(g_pids, num_trials=10):
    id2idx = {}
    for idx, pid in enumerate(g_pids):
        id2idx.setdefault(pid, []).append(idx)

    trials = []
    for seed in range(num_trials):
        random.seed(seed)
        chosen = [random.choice(id2idx[pid]) for pid in id2idx]
        trials.append(np.asarray(chosen, dtype=np.int64))
    return trials


def build_sysu_trials(g_pids, g_camids, num_trials=10):
    id2cam = {}
    for idx, (pid, camid) in enumerate(zip(g_pids, g_camids)):
        id2cam.setdefault(pid, {}).setdefault(camid, []).append(idx)

    trials = []
    for seed in range(num_trials):
        random.seed(seed)
        chosen = []
        for pid in id2cam:
            for camid in id2cam[pid]:
                chosen.append(random.choice(id2cam[pid][camid]))
        trials.append(np.asarray(chosen, dtype=np.int64))
    return trials


def per_query_sysu_one_trial(distmat, q_pids, g_pids, q_camids, g_camids):
    indices = np.argsort(distmat, axis=1)
    ap = np.full(len(q_pids), np.nan, dtype=np.float64)
    rank1 = np.full(len(q_pids), np.nan, dtype=np.float64)

    for q_idx, (q_pid, q_camid) in enumerate(zip(q_pids, q_camids)):
        order = indices[q_idx]
        remove = (q_camid == 3) & (g_camids[order] == 2)
        keep = np.invert(remove)
        matches = (g_pids[order] == q_pid).astype(np.int32)[keep]
        if not np.any(matches):
            continue
        rank1[q_idx] = float(matches[0])
        num_rel = matches.sum()
        cmc = matches.cumsum()
        precision = cmc / (np.arange(len(matches)) + 1.0)
        ap[q_idx] = float((precision * matches).sum() / num_rel)
    return ap, rank1


def per_query_trial_average(data, dataset):
    if dataset == "prcc":
        trials = build_prcc_trials(data["g_pids"])
        one_trial = per_query_market
    elif dataset == "sysumm01":
        trials = build_sysu_trials(data["g_pids"], data["g_camids"])
        one_trial = per_query_sysu_one_trial
    else:
        return per_query_market(**data)

    ap_trials = []
    r1_trials = []
    for trial in trials:
        trial_data = {
            "distmat": data["distmat"][:, trial],
            "q_pids": data["q_pids"],
            "g_pids": data["g_pids"][trial],
            "q_camids": data["q_camids"],
            "g_camids": data["g_camids"][trial],
        }
        ap, r1 = one_trial(**trial_data)
        ap_trials.append(ap)
        r1_trials.append(r1)
    return np.nanmean(np.stack(ap_trials, axis=0), axis=0), np.nanmean(np.stack(r1_trials, axis=0), axis=0)


def subset_stats(ap, r1, query_indices):
    ap_sub = ap[query_indices]
    r1_sub = r1[query_indices]
    valid = np.isfinite(ap_sub) & np.isfinite(r1_sub)
    if not np.any(valid):
        return float("nan"), float("nan"), 0
    return float(np.mean(r1_sub[valid])), float(np.mean(ap_sub[valid])), int(valid.sum())


def condition_name_from_path(path, dataset):
    suffix = f".{dataset}.npz"
    name = path.name
    if not name.endswith(suffix):
        return None
    return name[:-len(suffix)].replace("__", "+")


def discover_pairs(root, baseline_condition, dataset_filter):
    root = Path(root)
    datasets = {}
    for path in root.glob("*.npz"):
        parts = path.name.split(".")
        if len(parts) < 3:
            continue
        dataset = parts[-2]
        dataset = DATASET_ALIASES.get(dataset, dataset)
        if dataset_filter and dataset not in dataset_filter:
            continue
        condition = condition_name_from_path(path, dataset)
        if condition is None:
            continue
        datasets.setdefault(dataset, {})[condition] = path

    for dataset, conds in sorted(datasets.items()):
        if baseline_condition in conds and len(conds) > 1:
            yield dataset, conds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--roots", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--baseline-condition", default="alpha0")
    parser.add_argument("--fraction", type=float, default=0.30)
    parser.add_argument("--datasets", nargs="*", default=None)
    args = parser.parse_args()

    dataset_filter = None
    if args.datasets:
        dataset_filter = {DATASET_ALIASES.get(name, name) for name in args.datasets}

    rows = []
    seen = set()
    for root in args.roots:
        for dataset, conds in discover_pairs(root, args.baseline_condition, dataset_filter):
            key = (Path(root).resolve(), dataset)
            if key in seen:
                continue
            seen.add(key)

            baseline = load_npz(conds[args.baseline_condition])
            base_ap, base_r1 = per_query_trial_average(baseline, dataset)
            valid_indices = np.where(np.isfinite(base_ap) & np.isfinite(base_r1))[0]
            if len(valid_indices) == 0:
                continue

            order = valid_indices[np.argsort(base_ap[valid_indices])]
            count = max(1, int(math.ceil(len(order) * args.fraction)))
            splits = {
                "hard_bottom_30pct": order[:count],
                "easy_top_30pct": order[-count:],
                "all_valid": order,
            }

            condition_metrics = {}
            for condition, path in sorted(conds.items()):
                data = load_npz(path)
                ap, r1 = per_query_trial_average(data, dataset)
                condition_metrics[condition] = (ap, r1)

            for split_name, query_indices in splits.items():
                base_r1_split, base_map_split, n_valid = subset_stats(base_ap, base_r1, query_indices)
                for condition, (ap, r1) in condition_metrics.items():
                    r1_split, map_split, _ = subset_stats(ap, r1, query_indices)
                    rows.append({
                        "root": str(root),
                        "dataset": dataset,
                        "split": split_name,
                        "condition": condition,
                        "num_queries": n_valid,
                        "baseline_condition": args.baseline_condition,
                        "baseline_rank1": base_r1_split,
                        "baseline_mAP": base_map_split,
                        "rank1": r1_split,
                        "mAP": map_split,
                        "delta_rank1_vs_baseline": r1_split - base_r1_split,
                        "delta_mAP_vs_baseline": map_split - base_map_split,
                    })

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "root",
        "dataset",
        "split",
        "condition",
        "num_queries",
        "baseline_condition",
        "baseline_rank1",
        "baseline_mAP",
        "rank1",
        "mAP",
        "delta_rank1_vs_baseline",
        "delta_mAP_vs_baseline",
    ]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[DONE] wrote {out_path} with {len(rows)} rows")


if __name__ == "__main__":
    main()
