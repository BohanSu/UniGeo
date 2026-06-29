#!/usr/bin/env python3
"""Evaluate a trained checkpoint and optionally save distmats for rebuttal analysis."""

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import cfg
from datasets import make_combine_dataloader
from model import make_model
from utils.metrics import R1_mAP_eval


ALIASES = {
    "cuhk03": "dslr_cuhk03",
    "market": "market1501",
    "sysu": "sysumm01",
    "occ_duke": "occluded_duke",
}


def normalize_dataset_names(names):
    if not names:
        return None
    return [ALIASES.get(name, name) for name in names]


def strip_state_dict(state):
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    elif isinstance(state, dict) and "ema_model_state_dict" in state:
        state = state["ema_model_state_dict"]
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    return {k.replace("module.", ""): v for k, v in state.items()}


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


def should_save(args, dataset_name):
    if not args.save_distmats:
        return False
    distmat_datasets = normalize_dataset_names(args.distmat_datasets)
    return distmat_datasets is None or dataset_name in distmat_datasets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/ReID-Bank-V12-Dynamic-ReproLocked.yml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--save-distmats", action="store_true")
    parser.add_argument("--distmat-datasets", nargs="*", default=None)
    parser.add_argument("--visual-mode", default="normal")
    parser.add_argument("--use-dual-stream", choices=["true", "false", "config"], default="config")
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
    if args.use_dual_stream != "config":
        cfg.MODEL.USE_DUAL_STREAM = args.use_dual_stream == "true"
    cfg.TEST.IMS_PER_BATCH = args.batch_size
    cfg.TEST.VISUAL_MODE = args.visual_mode
    cfg.OUTPUT_DIR = str(out_dir)
    cfg.freeze()

    selected = normalize_dataset_names(args.datasets)
    _, val_loader_dict, _num_classes_list, total_classes, len_query_list, _combine_dataset = make_combine_dataloader(cfg)
    len_query_map = {name: length for name, length in zip(cfg.DATASETS.COMBINE_NAMES, len_query_list)}

    model = make_model(cfg, num_class=total_classes, camera_num=0, view_num=0)
    state = torch.load(args.checkpoint, map_location="cpu")
    msg = model.load_state_dict(strip_state_dict(state), strict=False)
    print(f"[LOAD] {args.checkpoint}", flush=True)
    print(f"[LOAD] {msg}", flush=True)
    model.to(torch.device(f"cuda:{args.gpu}"))
    model.eval()

    rows = []
    t0 = time.time()
    device = torch.device(f"cuda:{args.gpu}")
    for name, val_loader in val_loader_dict.items():
        if selected is not None and name not in selected:
            continue
        evaluator = R1_mAP_eval(len_query_map[name], max_rank=50, feat_norm=cfg.TEST.FEAT_NORM, dataset=name)
        evaluator.reset()
        imgpaths = []
        dataset_type = resolve_dataset_type(cfg, name)
        start = time.time()
        for img, pid, camid, camids, _vid, target_view, smpl_params, batch_imgpaths in val_loader:
            with torch.no_grad():
                img = img.to(device, non_blocking=True)
                camids = camids.to(device, non_blocking=True)
                target_view = target_view.to(device, non_blocking=True)
                smpl_params = smpl_params.to(device, non_blocking=True)
                feat = model(img, cam_label=camids, view_label=target_view, dataset_label=dataset_type, smpl_params=smpl_params)
                evaluator.update((feat, pid, camid))
                imgpaths.extend(batch_imgpaths)
        cmc, mAP, distmat, pids, camids, qf, gf = evaluator.compute()
        row = {
            "dataset": name,
            "rank1": float(cmc[0]),
            "rank5": float(cmc[4]) if len(cmc) > 4 else float("nan"),
            "rank10": float(cmc[9]) if len(cmc) > 9 else float("nan"),
            "mAP": float(mAP),
            "seconds": time.time() - start,
        }
        rows.append(row)
        print(f"[RESULT] {name:14s} R1 {row['rank1']*100:.2f} mAP {row['mAP']*100:.2f}", flush=True)
        if should_save(args, name):
            save_npz(out_dir / f"eval.{name}.npz", distmat, pids, camids, qf, gf, len_query_map[name], imgpaths)
        torch.cuda.empty_cache()

    csv_path = out_dir / "metrics.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset", "rank1", "rank5", "rank10", "mAP", "seconds"])
        writer.writeheader()
        writer.writerows(rows)
    with (out_dir / "run_args.json").open("w") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)
    print(f"[DONE] wrote {csv_path} in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
