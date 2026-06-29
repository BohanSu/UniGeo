#!/usr/bin/env python3
"""
Resume training from epoch 180 with reset learning rate scheduler
This allows continued training with effective learning rate
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.logger import setup_logger
from datasets import make_combine_dataloader
from model import make_model
from solver import make_optimizer
from solver.scheduler_factory import create_scheduler
from loss import make_loss
from processor import do_multi_scene_train
import random
import torch
import numpy as np
import os
import argparse
import logging
from config import cfg

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="ReID Continue Training with Reset LR")
    parser.add_argument("--config_file", default="configs/ReID-Bank-V12-Dynamic.yml", help="path to config file", type=str)
    parser.add_argument("--checkpoint", default="logs/ReID-Bank-DualStream-V12-Dynamic-seed1234/transformer_180.pth", 
                       help="checkpoint to load model from", type=str)
    parser.add_argument("--output_dir", default="./logs/ReID-Bank-DualStream-V12-Dynamic-Continue240", 
                       help="output directory", type=str)
    parser.add_argument("--max_epochs", default=240, type=int, help="maximum epochs to train")
    parser.add_argument("--eval_period", default=15, type=int, help="evaluation period")
    parser.add_argument("--gpu", default="1", type=str, help="GPU to use")
    
    args = parser.parse_args()
    
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    
    cfg.merge_from_file(args.config_file)
    cfg.defrost()
    cfg.OUTPUT_DIR = args.output_dir
    cfg.SOLVER.MAX_EPOCHS = args.max_epochs
    cfg.SOLVER.EVAL_PERIOD = args.eval_period
    cfg.SOLVER.CHECKPOINT_PERIOD = args.eval_period
    cfg.MODEL.DIST_TRAIN = False
    cfg.MODEL.DEVICE_ID = ['0']
    cfg.SOLVER.IMS_PER_BATCH = 60
    cfg.DATALOADER.NUM_WORKERS = 8
    cfg.freeze()
    
    set_seed(cfg.SOLVER.SEED)
    
    output_dir = cfg.OUTPUT_DIR
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    logger = setup_logger("VersReID", output_dir, if_train=True)
    logger.info("="*80)
    logger.info("CONTINUE TRAINING FROM EPOCH 180 WITH RESET LR SCHEDULER")
    logger.info("="*80)
    logger.info(f"Checkpoint: {args.checkpoint}")
    logger.info(f"Output: {args.output_dir}")
    logger.info(f"Max Epochs: {args.max_epochs}")
    logger.info(f"Eval Period: {args.eval_period}")
    logger.info("="*80)
    
    train_loader, val_loader_dict, num_classes_list, total_classes, len_query_list, combine_dataset = make_combine_dataloader(cfg)
    
    model = make_model(cfg, num_class=total_classes, camera_num=0, view_num=0)
    model.to('cuda:0')
    
    # Load checkpoint - MODEL WEIGHTS ONLY
    logger.info(f"Loading model weights from {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint)
    
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
    
    # Remove 'module.' prefix if present (from DDP training)
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
    
    model.load_state_dict(new_state_dict, strict=False)
    logger.info("Model weights loaded successfully!")
    
    # Create NEW optimizer and scheduler (reset learning rate)
    loss_fn, _, _ = make_loss(cfg, num_classes=total_classes)  # Returns (loss_func, center_criterion, circle_loss)
    
    # Create center criterion manually
    from loss.center_loss import CenterLoss
    if 'small' in cfg.MODEL.TRANSFORMER_TYPE:
        feat_dim = 384
    else:
        feat_dim = 768
    if cfg.MODEL.USE_DUAL_STREAM:
        feat_dim *= 2
    center_criterion = CenterLoss(num_classes=total_classes, feat_dim=feat_dim, use_gpu=True)
    
    optimizer, optimizer_center = make_optimizer(cfg, model, center_criterion)
    scheduler = create_scheduler(cfg, optimizer)
    
    logger.info("Created NEW optimizer and scheduler (learning rate reset)")
    logger.info(f"Initial learning rate: {cfg.SOLVER.BASE_LR}")
    
    # Start training from epoch 181 (but with fresh LR schedule)
    logger.info("Starting training from epoch 181 with reset learning rate...")
    do_multi_scene_train(
        cfg,
        model,
        center_criterion,
        train_loader,
        val_loader_dict,
        optimizer,
        optimizer_center,
        scheduler,
        loss_fn,
        len_query_list,
        combine_dataset,
        local_rank=0,
        start_epoch=181  # Continue from 181
    )
    
    logger.info("Training completed!")
