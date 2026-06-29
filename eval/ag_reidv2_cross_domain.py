from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader

from datasets.bases import ImageDataset
from datasets.make_combine_dataloader import val_collate_fn
from utils.metrics import R1_mAP_eval


DOMAIN_CAMIDS: Dict[str, Sequence[int]] = {
    "A": (0,),  # UAV / Aerial
    "C": (3,),  # CCTV
    "W": (2,),  # Wearable
}

DIRECTION_SPECS: Sequence[Tuple[str, str, str, str]] = (
    ("A2C", "A→C (Aerial→CCTV)", "A", "C"),
    ("A2W", "A→W (Aerial→Wearable)", "A", "W"),
    ("C2A", "C→A (CCTV→Aerial)", "C", "A"),
    ("W2A", "W→A (Wearable→Aerial)", "W", "A"),
)


@dataclass
class CrossDomainPack:
    desc: str
    loader: DataLoader
    len_query: int


def _build_val_transforms(cfg):
    return T.Compose([
        T.Resize(cfg.INPUT.SIZE_TEST),
        T.ToTensor(),
        T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
    ])


def _filter_by_cam(entries: List[Tuple[str, int, int, int]], target_camids: Sequence[int]):
    return [entry for entry in entries if entry[2] in target_camids]


def _build_direction_loader(cfg, entries, transforms):
    dataset = ImageDataset(entries, transforms)
    return DataLoader(
        dataset,
        batch_size=cfg.TEST.IMS_PER_BATCH,
        shuffle=False,
        num_workers=cfg.DATALOADER.NUM_WORKERS,
        collate_fn=val_collate_fn,
    )


def prepare_ag_reidv2_cross_domain(cfg, combine_dataset, logger=None):
    if cfg.DATASETS.NAMES != "combine":
        raise ValueError("AG-ReID.v2 跨域评估仅适用于组合数据设置。")
    if "ag_reidv2" not in cfg.DATASETS.COMBINE_NAMES:
        raise ValueError("未在 cfg.DATASETS.COMBINE_NAMES 中找到 'ag_reidv2'")

    ag_index = cfg.DATASETS.COMBINE_NAMES.index("ag_reidv2")
    ag_dataset_type = cfg.DATASETS.COMBINE_TYPE[ag_index]
    ag_query = combine_dataset.query_dict["ag_reidv2"]
    ag_gallery = combine_dataset.gallery_dict["ag_reidv2"]

    transforms = _build_val_transforms(cfg)
    packs = {}
    for short_name, desc, query_domain, gallery_domain in DIRECTION_SPECS:
        query_entries = _filter_by_cam(ag_query, DOMAIN_CAMIDS[query_domain])
        gallery_entries = _filter_by_cam(ag_gallery, DOMAIN_CAMIDS[gallery_domain])
        if not query_entries or not gallery_entries:
            if logger:
                logger.warning(
                    "{}: 找不到对应相机样本 (query: {}, gallery: {}).".format(
                        desc, len(query_entries), len(gallery_entries)
                    )
                )
            continue
        merged_entries = query_entries + gallery_entries
        packs[short_name] = CrossDomainPack(
            desc=desc,
            loader=_build_direction_loader(cfg, merged_entries, transforms),
            len_query=len(query_entries),
        )

    if not packs:
        raise RuntimeError("未能构建任何有效的跨域测试子集，请检查数据与相机标注。")

    return packs, ag_dataset_type


def iter_ag_reidv2_cross_domain(cfg, packs: Dict[str, CrossDomainPack], forward_fn, device):
    for short_name, pack in packs.items():
        evaluator = R1_mAP_eval(pack.len_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM, dataset=short_name)
        evaluator.reset()
        for _, (img, pid, camid, camids, vid, target_view, smpl_params, imgpath) in enumerate(pack.loader):
            with torch.no_grad():
                img = img.to(device)
                camids = camids.to(device)
                target_view = target_view.to(device)
                smpl_params = smpl_params.to(device)
                feat = forward_fn(img, camids, target_view, smpl_params)
                evaluator.update((feat, pid, camid))
        cmc, mAP, *_ = evaluator.compute()
        yield short_name, pack.desc, cmc, mAP

