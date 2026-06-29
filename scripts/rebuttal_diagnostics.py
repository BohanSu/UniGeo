#!/usr/bin/env python3
"""Eval-only diagnostics for UniGeo rebuttal experiments.

This script intentionally avoids changing the training path. It loads a trained
checkpoint, applies inference-time interventions, and writes per-dataset metrics
plus distmats for downstream hard-query analysis.
"""

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import cfg
from datasets import make_combine_dataloader
from model import make_model
from utils.metrics import R1_mAP_eval


DATASET_ALIASES = {
    "cuhk03": "dslr_cuhk03",
    "occ_duke": "occluded_duke",
    "sysu": "sysumm01",
    "market": "market1501",
}


class GateRecorder(nn.Module):
    def __init__(self, gate, mode):
        super().__init__()
        self.gate = gate
        self.mode = mode
        self.values = []
        self.raw_values = []

    def forward(self, x):
        raw = self.gate(x)
        if self.mode == "zero":
            out = torch.zeros_like(raw)
        elif self.mode == "one":
            out = torch.ones_like(raw)
        else:
            out = raw
        self.raw_values.append(raw.detach().float().cpu())
        self.values.append(out.detach().float().cpu())
        return out

    def reset(self):
        self.values = []
        self.raw_values = []

    def stats(self):
        if not self.values:
            return {}
        vals = torch.cat(self.values, dim=0).view(-1).numpy()
        raw = torch.cat(self.raw_values, dim=0).view(-1).numpy()
        return {
            "alpha_mean": float(vals.mean()),
            "alpha_std": float(vals.std()),
            "alpha_min": float(vals.min()),
            "alpha_max": float(vals.max()),
            "raw_alpha_mean": float(raw.mean()),
            "raw_alpha_std": float(raw.std()),
        }


def parse_condition(condition):
    parts = condition.split("+")
    alpha_mode = "normal"
    smpl_mode = "normal"
    image_mode = "normal"
    noise_sigma = 0.0

    for part in parts:
        part = part.strip().lower()
        if part in ("normal", ""):
            continue
        if part in ("alpha0", "alpha_zero"):
            alpha_mode = "zero"
        elif part in ("alpha1", "alpha_one"):
            alpha_mode = "one"
        elif part in ("smpl_zero", "zero_smpl"):
            smpl_mode = "zero"
        elif part in ("smpl_shuffle", "shuffle_smpl"):
            smpl_mode = "shuffle"
        elif part.startswith("smpl_noise"):
            smpl_mode = "noise"
            tokens = part.split("_")
            noise_sigma = float(tokens[-1]) if tokens[-1] else 0.05
        elif part in ("gray", "grayscale"):
            image_mode = "gray"
        elif part == "blur":
            image_mode = "blur"
        elif part in ("erase", "center_erase", "center-erasing"):
            image_mode = "erase"
        else:
            raise ValueError(f"Unknown condition token: {part}")
    return alpha_mode, smpl_mode, image_mode, noise_sigma


def apply_image_condition(img, mode):
    if mode == "normal":
        return img
    if mode == "gray":
        gray = img.mean(dim=1, keepdim=True)
        return gray.repeat(1, 3, 1, 1)
    if mode == "blur":
        return F.avg_pool2d(img, kernel_size=7, stride=1, padding=3)
    if mode == "erase":
        out = img.clone()
        _, _, h, w = out.shape
        h0, h1 = int(h * 0.30), int(h * 0.70)
        w0, w1 = int(w * 0.25), int(w * 0.75)
        out[:, :, h0:h1, w0:w1] = 0.0
        return out
    raise ValueError(mode)


def apply_smpl_condition(smpl, mode, sigma, generator):
    if mode == "normal":
        return smpl
    if mode == "zero":
        return torch.zeros_like(smpl)
    if mode == "noise":
        return smpl + sigma * torch.randn(smpl.shape, generator=generator, device=smpl.device, dtype=smpl.dtype)
    if mode == "shuffle":
        idx = torch.randperm(smpl.size(0), generator=generator, device=smpl.device)
        return smpl[idx]
    raise ValueError(mode)


def normalize_dataset_names(names):
    out = []
    for name in names:
        key = name.strip()
        out.append(DATASET_ALIASES.get(key, key))
    return out


def strip_state_dict(state):
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    elif isinstance(state, dict) and "ema_model_state_dict" in state:
        state = state["ema_model_state_dict"]
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    clean = {}
    for k, v in state.items():
        nk = k.replace("module.", "")
        clean[nk] = v
    return clean


def get_base_model(model):
    return model.module if hasattr(model, "module") else model


def attach_gate_recorder(model, alpha_mode):
    base_model = get_base_model(model)
    gate_parent = base_model.base
    if not hasattr(gate_parent, "gate_net"):
        return None, None, None
    original_gate = gate_parent.gate_net
    recorder = GateRecorder(original_gate, alpha_mode)
    gate_parent.gate_net = recorder
    return recorder, gate_parent, original_gate


def resolve_dataset_type(cfg_obj, dataset_name):
    mapping = {name: int(dtype) for name, dtype in zip(cfg_obj.DATASETS.COMBINE_NAMES, cfg_obj.DATASETS.COMBINE_TYPE)}
    if cfg_obj.TEST.ASSIGN_SCENE != -1:
        return cfg_obj.TEST.ASSIGN_SCENE
    if cfg_obj.MODEL.AUX_LOSS:
        return -1
    return mapping[dataset_name]


def save_npz(path, distmat, pids, camids, qf, gf, num_query, imgpaths):
    pids = np.asarray(pids)
    camids = np.asarray(camids)
    imgpaths = np.asarray(imgpaths)
    np.savez_compressed(
        path,
        distmat=distmat,
        q_pids=pids[:num_query],
        g_pids=pids[num_query:],
        q_camids=camids[:num_query],
        g_camids=camids[num_query:],
        q_imgpaths=imgpaths[:num_query],
        g_imgpaths=imgpaths[num_query:],
        qf=qf.cpu().numpy(),
        gf=gf.cpu().numpy(),
    )


def should_save_distmat(args, dataset_name):
    if not args.save_distmats:
        return False
    if not args.distmat_datasets:
        return True
    return dataset_name in normalize_dataset_names(args.distmat_datasets)


def run_condition(args, model, val_loader_dict, len_query_map, condition, selected_datasets, out_dir):
    alpha_mode, smpl_mode, image_mode, sigma = parse_condition(condition)
    recorder, gate_parent, original_gate = attach_gate_recorder(model, alpha_mode)
    device = torch.device(f"cuda:{args.gpu}")
    rng = torch.Generator(device=device)
    rng.manual_seed(args.seed + abs(hash(condition)) % 100000)

    rows = []
    model.eval()
    for name in selected_datasets:
        if name not in val_loader_dict:
            print(f"[WARN] skip unknown dataset {name}", flush=True)
            continue

        dataset_start = time.time()
        if recorder is not None:
            recorder.reset()
        evaluator = R1_mAP_eval(len_query_map[name], max_rank=50, feat_norm=cfg.TEST.FEAT_NORM, dataset=name)
        evaluator.reset()
        imgpaths = []
        dataset_type = resolve_dataset_type(cfg, name)

        for img, pid, camid, camids, _vid, target_view, smpl_params, batch_imgpaths in val_loader_dict[name]:
            with torch.no_grad():
                img = img.to(device, non_blocking=True)
                camids = camids.to(device, non_blocking=True)
                target_view = target_view.to(device, non_blocking=True)
                smpl_params = smpl_params.to(device, non_blocking=True)
                img = apply_image_condition(img, image_mode)
                smpl_params = apply_smpl_condition(smpl_params, smpl_mode, sigma, rng)
                feat = model(img, cam_label=camids, view_label=target_view, dataset_label=dataset_type, smpl_params=smpl_params)
                evaluator.update((feat, pid, camid))
                imgpaths.extend(batch_imgpaths)

        cmc, mAP, distmat, pids, camids, qf, gf = evaluator.compute()
        alpha_stats = recorder.stats() if recorder is not None else {}
        elapsed = time.time() - dataset_start
        row = {
            "condition": condition,
            "dataset": name,
            "rank1": float(cmc[0]),
            "rank5": float(cmc[4]) if len(cmc) > 4 else float("nan"),
            "rank10": float(cmc[9]) if len(cmc) > 9 else float("nan"),
            "mAP": float(mAP),
            "seconds": elapsed,
        }
        row.update(alpha_stats)
        rows.append(row)
        print(
            f"[RESULT] {condition:>18s} | {name:14s} | R1 {row['rank1']*100:.2f} | "
            f"mAP {row['mAP']*100:.2f} | alpha {row.get('alpha_mean', float('nan')):.4f} | {elapsed:.1f}s",
            flush=True,
        )
        if should_save_distmat(args, name):
            save_npz(
                out_dir / f"{condition.replace('+', '__')}.{name}.npz",
                distmat,
                pids,
                camids,
                qf,
                gf,
                len_query_map[name],
                imgpaths,
            )
        torch.cuda.empty_cache()

    if gate_parent is not None:
        gate_parent.gate_net = original_gate
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/ReID-Bank-V12-Dynamic.yml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--conditions", nargs="+", required=True)
    parser.add_argument("--save-distmats", action="store_true")
    parser.add_argument("--distmat-datasets", nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    torch.cuda.set_device(args.gpu)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg.defrost()
    cfg.merge_from_file(args.config)
    cfg.MODEL.DIST_TRAIN = False
    cfg.MODEL.DEVICE_ID = [str(args.gpu)]
    cfg.MODEL.PRETRAIN_CHOICE = "none"
    cfg.TEST.IMS_PER_BATCH = args.batch_size
    cfg.OUTPUT_DIR = str(out_dir)
    cfg.freeze()

    _, val_loader_dict, _num_classes_list, total_classes, len_query_list, _combine_dataset = make_combine_dataloader(cfg)
    len_query_map = {name: length for name, length in zip(cfg.DATASETS.COMBINE_NAMES, len_query_list)}

    model = make_model(cfg, num_class=total_classes, camera_num=0, view_num=0)
    state = torch.load(args.checkpoint, map_location="cpu")
    msg = model.load_state_dict(strip_state_dict(state), strict=False)
    print(f"[LOAD] {args.checkpoint}", flush=True)
    print(f"[LOAD] {msg}", flush=True)
    model.to(torch.device(f"cuda:{args.gpu}"))
    model.eval()

    selected_datasets = normalize_dataset_names(args.datasets)
    all_rows = []
    t0 = time.time()
    for condition in args.conditions:
        print(f"[CONDITION] {condition}", flush=True)
        rows = run_condition(args, model, val_loader_dict, len_query_map, condition, selected_datasets, out_dir)
        all_rows.extend(rows)

    csv_path = out_dir / "metrics.csv"
    fieldnames = sorted({k for row in all_rows for k in row.keys()})
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    with open(out_dir / "run_args.json", "w") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    print(f"[DONE] wrote {csv_path} in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
