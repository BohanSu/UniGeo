# encoding: utf-8
"""
@author:  Drinky Yan
@contact: yanjk3@mail2.sysu.edu.cn
"""
import torch
import torchvision.transforms as T
from torchvision.transforms import InterpolationMode
from torch.utils.data import DataLoader
import random
import numpy as np
import os

import logging
from .bases import CombineImageDataset, ImageDataset
from timm.data.random_erasing import RandomErasing
from .sampler import RandomIdentitySamplerCombine, SceneBalanceSampler, DistributedRandomIdentitySampler
from torch.utils.data.distributed import DistributedSampler
from .market1501 import Market1501
from .msmt17 import MSMT17
from .occluded_duke import OccDukeMTMCreID
from .prcc import PRCC
from .preprocessing import GlobalCJ, GlobalGS, GlobalBlur, LocalCJ, LocalGS, LocalBlur, ImageNetPolicy
from .advanced_transforms import RectangularPatchDropout, SMPLNoise, RandomPerspective
from .combine import CombineDataset
from .celebrity import Celebrity
from .sysu_mm01 import SysuMM01
from .dslr_cuhk03 import DSLR_CUHK03
from .ag_reidv2 import AGReIDv2
from .uavhuman import UAVHuman

__factory = {
    'market1501': Market1501,
    'msmt17': MSMT17,
    'prcc': PRCC,
    'occluded_duke': OccDukeMTMCreID,
    'combine': CombineDataset,
    'celebrity': Celebrity,
    'sysumm01': SysuMM01,
    'dslr_cuhk03': DSLR_CUHK03,
    'ag_reidv2': AGReIDv2,
    'uavhuman': UAVHuman
}       


def _forced_visual_transforms(mode):
    mode = str(mode).lower()
    if mode == 'normal':
        return []
    if mode == 'gray':
        return [T.Grayscale(num_output_channels=3)]
    if mode == 'blur':
        return [T.GaussianBlur(kernel_size=7, sigma=(2.0, 2.0))]
    if mode == 'gray_blur':
        return [
            T.Grayscale(num_output_channels=3),
            T.GaussianBlur(kernel_size=7, sigma=(2.0, 2.0)),
        ]
    raise ValueError("Unsupported visual mode '{}'. Expected normal, gray, blur, or gray_blur.".format(mode))


def _seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def train_collate_fn(batch):
    imgs, pids, camids, viewids, datasetids, smpl_params, _ = zip(*batch)
    pids = torch.tensor(pids, dtype=torch.int64)
    camids = torch.tensor(camids, dtype=torch.int64)
    viewids = torch.tensor(viewids, dtype=torch.int64)
    datasetids = torch.tensor(datasetids, dtype=torch.int64)
    smpl_params = torch.stack(smpl_params, dim=0)
    return torch.stack(imgs, dim=0), pids, camids, viewids, datasetids, smpl_params


def val_collate_fn(batch):
    imgs, pids, camids, viewids, smpl_params, img_paths = zip(*batch)
    viewids_batch = torch.tensor(viewids, dtype=torch.int64)
    camids_batch = torch.tensor(camids, dtype=torch.int64)
    smpl_params = torch.stack(smpl_params, dim=0)
    return torch.stack(imgs, dim=0), pids, camids, camids_batch, viewids, viewids_batch, smpl_params, img_paths


def make_combine_dataloader(cfg):
    num_workers = cfg.DATALOADER.NUM_WORKERS
    strict_det = os.environ.get("VERSREID_STRICT_DETERMINISM", "0") == "1"

    rank = 0
    loader_seed_kwargs = {}
    if strict_det:
        if cfg.MODEL.DIST_TRAIN and torch.distributed.is_available() and torch.distributed.is_initialized():
            rank = torch.distributed.get_rank()
        data_gen = torch.Generator()
        data_gen.manual_seed(int(cfg.SOLVER.SEED) + rank)
        loader_seed_kwargs = {
            'worker_init_fn': _seed_worker,
            'generator': data_gen,
        }

    assert cfg.DATASETS.NAMES == 'combine'
    num_scenes = len(set(cfg.DATASETS.COMBINE_TYPE))
    dataset = __factory[cfg.DATASETS.NAMES](names=cfg.DATASETS.COMBINE_NAMES,
                                            roots=cfg.DATASETS.ROOTS,
                                            subset_type=cfg.DATASETS.COMBINE_TYPE,
                                            combine_pid=cfg.DATASETS.COMBINE_PID)

    total_iter = len(dataset.train) // cfg.SOLVER.IMS_PER_BATCH * cfg.SOLVER.MAX_EPOCHS

    train_forced_visual = _forced_visual_transforms(cfg.INPUT.TRAIN_VISUAL_MODE)
    test_forced_visual = _forced_visual_transforms(cfg.TEST.VISUAL_MODE)

    if not cfg.INPUT.AUTO_AUG:
        train_transforms = T.Compose([T.Resize(cfg.INPUT.SIZE_TRAIN, interpolation=InterpolationMode.BICUBIC),
                                      T.RandomHorizontalFlip(p=cfg.INPUT.PROB),
                                      T.Pad(cfg.INPUT.PADDING),
                                      T.RandomCrop(cfg.INPUT.SIZE_TRAIN),
                                      RandomPerspective(p=cfg.INPUT.RPER_PROB)]
                                     + train_forced_visual +
                                     [GlobalCJ(probability=cfg.INPUT.GCJ_PROB),  # Global Color Jitter
                                      GlobalGS(probability=cfg.INPUT.GGS_PROB),  # Global Gray scale
                                      GlobalBlur(probability=cfg.INPUT.GB_PROB),  # Global Blur
                                      LocalCJ(probability=cfg.INPUT.LCJ_PROB),  # Local Color Jitter
                                      LocalGS(probability=cfg.INPUT.LGS_PROB),  # Local Gray scale
                                      LocalBlur(probability=cfg.INPUT.LB_PROB),  # Local Blur
                                      T.ToTensor(),
                                      T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
                                      RectangularPatchDropout(probability=cfg.INPUT.RECT_DROPOUT_PROB),
                                      RandomErasing(probability=cfg.INPUT.RE_PROB, mode='pixel', max_count=1,
                                                    device='cpu')])
    else:
        train_transforms = T.Compose([T.Resize(cfg.INPUT.SIZE_TRAIN, interpolation=InterpolationMode.BICUBIC),
                                      T.Pad(cfg.INPUT.PADDING),
                                      T.RandomCrop(cfg.INPUT.SIZE_TRAIN),
                                      ImageNetPolicy(total_iter=total_iter)]
                                     + train_forced_visual +
                                     [
                                      T.ToTensor(),
                                      T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
                                      RectangularPatchDropout(probability=cfg.INPUT.RECT_DROPOUT_PROB),
                                      RandomErasing(probability=cfg.INPUT.RE_PROB, mode='pixel', max_count=1,
                                                    device='cpu')])

    # SMPL Transform
    smpl_transform = None
    if cfg.INPUT.SMPL_NOISE_PROB > 0:
        smpl_transform = SMPLNoise(prob=cfg.INPUT.SMPL_NOISE_PROB)

    val_transforms = T.Compose([
        T.Resize(cfg.INPUT.SIZE_TEST),
        *test_forced_visual,
        T.ToTensor(),
        T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD)
    ])

    train_set = CombineImageDataset(dataset.train, train_transforms, load_smpl=cfg.MODEL.USE_HYPER or cfg.MODEL.USE_DUAL_STREAM, smpl_transform=smpl_transform)

    # classes for every scene
    num_classes_list = dataset.classes_train_subset
    # total classes
    total_classes = dataset.total_classes
    # nums of images for every scene
    len_train_list = dataset.len_train_subset
    # nums of query for every testing set
    len_query_list = dataset.len_query_list

    if 'triplet' in cfg.DATALOADER.COMBINE_SAMPLER:
        if cfg.MODEL.DIST_TRAIN:
            logging.getLogger("VersReID").info('using distributed triplet sampler')
            import torch.distributed as dist
            world_size = dist.get_world_size()
            batch_size = cfg.SOLVER.IMS_PER_BATCH // world_size
            train_loader = DataLoader(train_set,
                                      batch_size=batch_size,
                                      sampler=DistributedRandomIdentitySampler(dataset.train,
                                                                               batch_size,
                                                                               cfg.DATALOADER.NUM_INSTANCE),
                                      num_workers=num_workers,
                                      collate_fn=train_collate_fn,
                                      **loader_seed_kwargs)
        else:
            train_loader = DataLoader(train_set,
                                      batch_size=cfg.SOLVER.IMS_PER_BATCH,
                                      sampler=RandomIdentitySamplerCombine(dataset.train,
                                                                           cfg.SOLVER.IMS_PER_BATCH,
                                                                           cfg.DATALOADER.NUM_INSTANCE),
                                      num_workers=num_workers,
                                      collate_fn=train_collate_fn,
                                      **loader_seed_kwargs)
    elif cfg.DATALOADER.COMBINE_SAMPLER == 'scene_balance':
        train_loader = DataLoader(train_set,
                                  batch_size=cfg.SOLVER.IMS_PER_BATCH,
                                  sampler=SceneBalanceSampler(dataset.train,
                                                              cfg.SOLVER.IMS_PER_BATCH,
                                                              cfg.DATALOADER.NUM_INSTANCE,
                                                              len_train_list,
                                                              num_scenes),
                                  num_workers=num_workers,
                                  collate_fn=train_collate_fn,
                                  **loader_seed_kwargs)
    elif cfg.DATALOADER.COMBINE_SAMPLER == 'softmax':
        logging.getLogger("VersReID").info('using softmax sampler')
        train_loader = DataLoader(train_set,
                                  batch_size=cfg.SOLVER.IMS_PER_BATCH,
                                  shuffle=True,
                                  num_workers=num_workers,
                                  collate_fn=train_collate_fn,
                                  **loader_seed_kwargs)
    else:
        logging.getLogger("VersReID").info('unsupported sampler! expected softmax or triplet but got {}'.format(cfg.SAMPLER))

    val_set_dict = {}
    val_loader_dict = {}
    for name in cfg.DATASETS.COMBINE_NAMES:
        val_set_dict[name] = ImageDataset(dataset.query_dict[name] + dataset.gallery_dict[name],
                                          val_transforms, load_smpl=cfg.MODEL.USE_HYPER or cfg.MODEL.USE_DUAL_STREAM)
        val_loader_dict[name] = DataLoader(val_set_dict[name],
                                           batch_size=cfg.TEST.IMS_PER_BATCH,
                                           shuffle=False,
                                           num_workers=num_workers,
                                           collate_fn=val_collate_fn,
                                           **loader_seed_kwargs)

    return train_loader, val_loader_dict, num_classes_list, total_classes, len_query_list, dataset
