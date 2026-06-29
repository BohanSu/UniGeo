#!/usr/bin/env python3
"""SMPL-only ReID diagnostics for rebuttal.

This script measures how discriminative cached monocular SMPL parameters are
without using image pixels. It reports both a raw standardized SMPL metric and
a small supervised MLP embedding trained on the training IDs of each dataset.
The goal is to answer whether monocular geometry alone is a strong identity
descriptor on holistic ReID benchmarks.
"""

import argparse
import csv
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_DATA_ROOT = Path(os.environ.get("VERSREID_DATA_ROOT", REPO_ROOT / "data"))

from datasets.market1501 import Market1501
from datasets.msmt17 import MSMT17
from datasets.dslr_cuhk03 import DSLR_CUHK03
from datasets.prcc import PRCC
from datasets.occluded_duke import OccDukeMTMCreID
from datasets.sysu_mm01 import SysuMM01
from datasets.celebrity import Celebrity
from utils.metrics import eval_func, eval_prcc, eval_sysumm01


DATASET_RELATIVE_ROOTS = {
    "dslr_cuhk03": (DSLR_CUHK03, "MLR-CUHK03"),
    "market1501": (Market1501, "Market-1501"),
    "msmt17": (MSMT17, "MSMT17_V2"),
    "celebrity": (Celebrity, "Celeb-reID"),
    "prcc": (PRCC, "prcc"),
    "occluded_duke": (OccDukeMTMCreID, "Occluded-DukeMTMC-Dataset/Occluded_Duke"),
    "sysumm01": (SysuMM01, "SYSU-MM01"),
}

MODES = {
    "full": slice(0, 82),
    "pose_all": slice(0, 72),
    "local_pose": slice(3, 72),
    "global_shape": None,
    "shape": slice(72, 82),
}


class SmplMLP(nn.Module):
    def __init__(self, in_dim, num_classes, emb_dim=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(256, emb_dim),
            nn.BatchNorm1d(emb_dim),
        )
        self.classifier = nn.Linear(emb_dim, num_classes, bias=False)

    def forward(self, x):
        emb = self.encoder(x)
        if self.training:
            return emb, self.classifier(F.relu(emb))
        return emb


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def smpl_path(img_path):
    img_path = os.path.normpath(img_path)
    data_root = os.path.normpath(os.environ.get("VERSREID_DATA_ROOT", str(DEFAULT_DATA_ROOT)))
    try:
        rel_path = os.path.relpath(img_path, data_root)
        if not rel_path.startswith(".."):
            return os.path.splitext(os.path.join(data_root, "hmr2_features", rel_path))[0] + ".npy"
    except ValueError:
        pass

    marker = f"{os.sep}data{os.sep}"
    if marker in img_path:
        prefix, suffix = img_path.split(marker, 1)
        return os.path.splitext(prefix + marker + os.path.join("hmr2_features", suffix))[0] + ".npy"

    return os.path.splitext(img_path)[0] + ".npy"


def load_smpl_vector(img_path):
    path = smpl_path(img_path)
    if not os.path.exists(path):
        return np.zeros(82, dtype=np.float32), False
    try:
        arr = np.load(path).astype(np.float32)
        if arr.shape[0] != 82:
            return np.zeros(82, dtype=np.float32), False
        return arr, True
    except Exception:
        return np.zeros(82, dtype=np.float32), False


def select_mode(x, mode):
    if mode == "global_shape":
        return np.concatenate([x[:, :3], x[:, 72:]], axis=1)
    sl = MODES[mode]
    return x[:, sl]


def collect_split(split):
    xs, pids, camids, valid = [], [], [], []
    for item in split:
        img_path, pid, camid, _trackid = item
        vec, ok = load_smpl_vector(img_path)
        xs.append(vec)
        pids.append(pid)
        camids.append(camid)
        valid.append(ok)
    return (
        np.stack(xs).astype(np.float32),
        np.asarray(pids, dtype=np.int64),
        np.asarray(camids, dtype=np.int64),
        np.asarray(valid, dtype=bool),
    )


def standardize(train_x, *arrays):
    mean = train_x.mean(axis=0, keepdims=True)
    std = train_x.std(axis=0, keepdims=True)
    std = np.maximum(std, 1e-6)
    return [(arr - mean) / std for arr in arrays]


def l2_normalize_np(x):
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norm, 1e-12)


def euclidean_dist(qf, gf):
    q2 = np.sum(qf * qf, axis=1, keepdims=True)
    g2 = np.sum(gf * gf, axis=1, keepdims=True).T
    return q2 + g2 - 2.0 * np.matmul(qf, gf.T)


def evaluate(dataset_name, qf, gf, q_pids, g_pids, q_camids, g_camids):
    distmat = euclidean_dist(qf, gf)
    if dataset_name == "prcc":
        cmc, mAP, _ = eval_prcc(distmat, q_pids, g_pids, q_camids, g_camids)
    elif dataset_name == "sysumm01":
        cmc, mAP, _ = eval_sysumm01(distmat, q_pids, g_pids, q_camids, g_camids)
    else:
        cmc, mAP = eval_func(distmat, q_pids, g_pids, q_camids, g_camids)
    return float(cmc[0]), float(mAP)


def train_mlp(train_x, train_y, q_x, g_x, args):
    labels = np.unique(train_y)
    label_map = {pid: i for i, pid in enumerate(labels.tolist())}
    y = np.asarray([label_map[int(pid)] for pid in train_y], dtype=np.int64)

    device = torch.device(args.device if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    model = SmplMLP(train_x.shape[1], len(labels), emb_dim=args.emb_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    ds = TensorDataset(torch.from_numpy(train_x).float(), torch.from_numpy(y).long())
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=False)

    model.train()
    for _epoch in range(args.epochs):
        for bx, by in loader:
            bx = bx.to(device)
            by = by.to(device)
            emb, logits = model(bx)
            loss = F.cross_entropy(logits, by)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    model.eval()
    outs = []
    with torch.no_grad():
        for arr in (q_x, g_x):
            chunks = []
            for i in range(0, len(arr), args.eval_batch_size):
                bx = torch.from_numpy(arr[i:i + args.eval_batch_size]).float().to(device)
                emb = model(bx)
                chunks.append(F.normalize(emb, dim=1).cpu().numpy())
            outs.append(np.concatenate(chunks, axis=0))
    return outs[0], outs[1]


def run_dataset(dataset_name, args):
    cls, relative_root = DATASET_RELATIVE_ROOTS[dataset_name]
    root = str(Path(args.data_root) / relative_root)
    dataset = cls(root=root, verbose=False, pid_begin=0)
    train_raw, train_pids, _train_camids, train_valid = collect_split(dataset.train)
    query_raw, q_pids, q_camids, query_valid = collect_split(dataset.query)
    gallery_raw, g_pids, g_camids, gallery_valid = collect_split(dataset.gallery)

    rows = []
    for mode in args.modes:
        tr = select_mode(train_raw, mode)
        q = select_mode(query_raw, mode)
        g = select_mode(gallery_raw, mode)
        tr, q, g = standardize(tr, tr, q, g)

        raw_q = l2_normalize_np(q)
        raw_g = l2_normalize_np(g)
        raw_r1, raw_map = evaluate(dataset_name, raw_q, raw_g, q_pids, g_pids, q_camids, g_camids)
        rows.append({
            "dataset": dataset_name,
            "mode": mode,
            "method": "raw_standardized",
            "train_valid": float(train_valid.mean()),
            "query_valid": float(query_valid.mean()),
            "gallery_valid": float(gallery_valid.mean()),
            "rank1": raw_r1,
            "mAP": raw_map,
            "num_train": len(train_raw),
            "num_query": len(query_raw),
            "num_gallery": len(gallery_raw),
        })

        mlp_q, mlp_g = train_mlp(tr, train_pids, q, g, args)
        mlp_r1, mlp_map = evaluate(dataset_name, mlp_q, mlp_g, q_pids, g_pids, q_camids, g_camids)
        rows.append({
            "dataset": dataset_name,
            "mode": mode,
            "method": "trained_mlp",
            "train_valid": float(train_valid.mean()),
            "query_valid": float(query_valid.mean()),
            "gallery_valid": float(gallery_valid.mean()),
            "rank1": mlp_r1,
            "mAP": mlp_map,
            "num_train": len(train_raw),
            "num_query": len(query_raw),
            "num_gallery": len(gallery_raw),
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["dslr_cuhk03", "market1501", "msmt17", "prcc", "occluded_duke", "sysumm01"])
    parser.add_argument("--modes", nargs="+", default=["full", "local_pose", "global_shape", "shape"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--eval-batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--emb-dim", type=int, default=128)
    args = parser.parse_args()

    set_seed(args.seed)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for dataset_name in args.datasets:
        rows = run_dataset(dataset_name, args)
        all_rows.extend(rows)
        with out_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"finished {dataset_name}", flush=True)


if __name__ == "__main__":
    main()
