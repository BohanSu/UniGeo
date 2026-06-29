# encoding: utf-8
"""
@author:  Drinky Yan
@contact: yanjk3@mail2.sysu.edu.cn
"""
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


import torch.distributed as dist

def set_seed(seed):
    strict_det = os.environ.get("VERSREID_STRICT_DETERMINISM", "0") == "1"
    if strict_det:
        os.environ.setdefault("PYTHONHASHSEED", str(seed))
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    if strict_det:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        # Legacy-compatible mode: closer to original training behavior.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="ReID Multi-scene Training")
    parser.add_argument("--config_file", default="", help="path to config file", type=str)
    parser.add_argument("--local_rank", default=0, type=int)
    parser.add_argument("--local-rank", default=0, type=int)
    parser.add_argument("opts", help="Modify config options using the command-line", default=None,
                        nargs=argparse.REMAINDER)
    args = parser.parse_args()

    if 'LOCAL_RANK' in os.environ:
        args.local_rank = int(os.environ['LOCAL_RANK'])

    if args.config_file != "":
        cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()

    set_seed(cfg.SOLVER.SEED)

    if cfg.MODEL.DIST_TRAIN:
        # Parse DEVICE_ID to determine which physical GPUs to use
        import ast
        device_ids = []
        raw_ids = cfg.MODEL.DEVICE_ID
        try:
            if isinstance(raw_ids, tuple):
                 device_ids = [int(x) for x in raw_ids]
            elif isinstance(raw_ids, list):
                if len(raw_ids) > 0:
                     first = raw_ids[0]
                     if isinstance(first, str) and first.startswith('(') and first.endswith(')'):
                          parsed = ast.literal_eval(first)
                          device_ids = [int(x) for x in parsed]
                if not device_ids:
                     device_ids = [int(x) for x in raw_ids]
            elif isinstance(raw_ids, str):
                 if raw_ids.startswith('(') or raw_ids.startswith('['):
                     parsed = ast.literal_eval(raw_ids)
                     device_ids = [int(x) for x in parsed]
                 else:
                     device_ids = [int(raw_ids)]
        except Exception as e:
            print(f"Error parsing DEVICE_ID: {e}")
            device_ids = [0, 1] # Fallback
            
        # Map local_rank (0, 1) to physical device ID (e.g., 2, 3)
        if args.local_rank < len(device_ids):
            physical_device_id = device_ids[args.local_rank]
        else:
            physical_device_id = args.local_rank # Fallback
            
        print(f"DEBUG: rank={args.local_rank}, device_ids={device_ids}, physical={physical_device_id}, visible={os.environ.get('CUDA_VISIBLE_DEVICES')}")
        torch.cuda.set_device(physical_device_id)
        dist.init_process_group(backend='nccl', init_method='env://')

    output_dir = cfg.OUTPUT_DIR
    if output_dir and not os.path.exists(output_dir) and args.local_rank == 0:
        os.makedirs(output_dir)

    # Check if resuming training
    is_resuming = bool(cfg.SOLVER.RESUME)
    
    if args.local_rank == 0:
        logger = setup_logger("VersReID", output_dir, if_train=True, append=is_resuming)
    else:
        logger = setup_logger("VersReID", None, if_train=True, append=is_resuming)
        logger.setLevel(logging.ERROR)
    
    # Add separator if resuming
    if is_resuming and args.local_rank == 0:
        logger.info("=" * 80)
        logger.info("RESUMING TRAINING FROM CHECKPOINT")
        logger.info("=" * 80)
    
    if args.local_rank == 0:
        logger.info("Saving model in the path :{}".format(cfg.OUTPUT_DIR))
        logger.info(args)

    if args.config_file != "":
        if args.local_rank == 0:
            logger.info("Loaded configuration file {}".format(args.config_file))
            with open(args.config_file, 'r') as cf:
                config_str = "\n" + cf.read()
                logger.info(config_str)
    if args.local_rank == 0:
        logger.info("Running with config:\n{}".format(cfg))

    if cfg.MODEL.DIST_TRAIN:
        # raise NotImplementedError
        pass
    else:
        # CUDA_VISIBLE_DEVICES is ignored if torch is already initialized
        pass
    
    train_loader, val_loader_dict, num_classes_list, total_classes, len_query_list, combine_dataset = make_combine_dataloader(cfg)

    model = make_model(cfg, num_class=total_classes, camera_num=0, view_num=0)
    
    if 'DIST_TRAIN' in cfg.MODEL and cfg.MODEL.DIST_TRAIN:
        # Re-calculate physical_device_id as args.local_rank is just the process index (0,1)
        # We need the actual GPU ID (e.g. 4,5)
        import ast
        device_ids = []
        raw_ids = cfg.MODEL.DEVICE_ID
        try:
             if isinstance(raw_ids, tuple):
                  device_ids = [int(x) for x in raw_ids]
             elif isinstance(raw_ids, list):
                 if len(raw_ids) > 0:
                      first = raw_ids[0]
                      if isinstance(first, str) and first.startswith('(') and first.endswith(')'):
                           parsed = ast.literal_eval(first)
                           device_ids = [int(x) for x in parsed]
                 if not device_ids:
                      device_ids = [int(x) for x in raw_ids]
             elif isinstance(raw_ids, str):
                  if raw_ids.startswith('(') or raw_ids.startswith('['):
                      parsed = ast.literal_eval(raw_ids)
                      device_ids = [int(x) for x in parsed]
                  else:
                      device_ids = [int(raw_ids)]
        except:
             device_ids = [0, 1]
             
        if args.local_rank < len(device_ids):
             physical_device_id = device_ids[args.local_rank]
        else:
             physical_device_id = args.local_rank
             
        # Update args.local_rank to physical device ID for processor usage
        args.local_rank = physical_device_id
        
        model.to(physical_device_id)
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[physical_device_id], output_device=physical_device_id, find_unused_parameters=True)
    else:
        # Parse DEVICE_ID to handle tuple strings like "('0','1')"
        import ast
        device_ids = []
        raw_ids = cfg.MODEL.DEVICE_ID
        
        try:
            if isinstance(raw_ids, tuple):
                 device_ids = [int(x) for x in raw_ids]
            elif isinstance(raw_ids, list):
                if len(raw_ids) > 0:
                     first = raw_ids[0]
                     if isinstance(first, str) and first.startswith('(') and first.endswith(')'):
                          parsed = ast.literal_eval(first)
                          device_ids = [int(x) for x in parsed]
                if not device_ids:
                     device_ids = [int(x) for x in raw_ids]
            elif isinstance(raw_ids, str):
                 if raw_ids.startswith('(') or raw_ids.startswith('['):
                     parsed = ast.literal_eval(raw_ids)
                     device_ids = [int(x) for x in parsed]
                 else:
                     device_ids = [int(raw_ids)]
        except Exception as e:
            print(f"Error parsing DEVICE_ID: {e}")
            
        # Fallback
        if not device_ids:
            device_ids = [0]
            
        logger.info(f"Using DataParallel with device_ids: {device_ids}")
        
        # Move to primary device first
        primary_device = device_ids[0]
        model.to(f"cuda:{primary_device}")
        
        # Update local_rank for processor to use correct device
        args.local_rank = primary_device
        
        if len(device_ids) > 1:
            model = torch.nn.DataParallel(model, device_ids=device_ids)

    loss_func, center_criterion, circle_loss = make_loss(cfg, num_classes=total_classes)

    # Move circle_loss to GPU if it exists
    if circle_loss is not None:
        circle_loss = circle_loss.cuda()
        if cfg.MODEL.DIST_TRAIN:
            circle_loss = torch.nn.parallel.DistributedDataParallel(circle_loss, device_ids=[physical_device_id], output_device=physical_device_id, find_unused_parameters=False)
            # Recreate loss_func with wrapped circle_loss
            loss_func, _, _ = make_loss(cfg, num_classes=total_classes, circle_loss=circle_loss)

    optimizer, optimizer_center = make_optimizer(cfg, model, center_criterion, circle_loss)

    scheduler = create_scheduler(cfg, optimizer)

    # Resume from checkpoint if specified
    start_epoch = 1
    if cfg.SOLVER.RESUME:
        logger.info("Loading checkpoint from {}".format(cfg.SOLVER.RESUME))
        checkpoint = torch.load(cfg.SOLVER.RESUME, map_location='cpu')
        
        # Check if this is a full checkpoint (with optimizer/scheduler) or model-only
        if 'model_state_dict' in checkpoint:
            # Full checkpoint with training state
            logger.info("Loading full checkpoint (model + optimizer + scheduler)")
            model_state = {k: v for k, v in checkpoint['model_state_dict'].items() if 'classifier' not in k}
            msg = model.load_state_dict(model_state, strict=False)
            logger.info("Model loaded: {}".format(msg))
            
            # Move model to GPU before loading optimizer state
            model.to(torch.device("cuda"))
            
            if 'optimizer_state_dict' in checkpoint:
                try:
                    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                    # Move optimizer states to GPU
                    for state in optimizer.state.values():
                        for k, v in state.items():
                            if isinstance(v, torch.Tensor):
                                state[k] = v.cuda()
                    logger.info("Optimizer state loaded")
                except Exception as e:
                    logger.warning("Failed to load optimizer state: {}".format(e))
            
            if 'optimizer_center_state_dict' in checkpoint and optimizer_center is not None:
                try:
                    optimizer_center.load_state_dict(checkpoint['optimizer_center_state_dict'])
                    # Move optimizer states to GPU
                    for state in optimizer_center.state.values():
                        for k, v in state.items():
                            if isinstance(v, torch.Tensor):
                                state[k] = v.cuda()
                    logger.info("Center optimizer state loaded")
                except Exception as e:
                    logger.warning("Failed to load center optimizer state: {}".format(e))
            
            if 'scheduler_state_dict' in checkpoint:
                try:
                    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                    logger.info("Scheduler state loaded")
                except Exception as e:
                    logger.warning("Failed to load scheduler state: {}".format(e))
            
            start_epoch = checkpoint.get('epoch', 1) + 1
            logger.info("Resuming from epoch {} (checkpoint was at epoch {})".format(start_epoch, checkpoint.get('epoch', 'unknown')))
        else:
            # Model-only checkpoint (old format, backward compatibility)
            logger.info("Loading model-only checkpoint (optimizer/scheduler will be reinitialized)")
            model_state = {k: v for k, v in checkpoint.items() if 'classifier' not in k}
            msg = model.load_state_dict(model_state, strict=False)
            logger.info("Model loaded: {}".format(msg))
            
            # Move model to GPU
            model.to(torch.device("cuda"))
            
            # Try to extract epoch number from checkpoint filename
            import re
            match = re.search(r'(\d+)\.pth', cfg.SOLVER.RESUME)
            if match:
                start_epoch = int(match.group(1)) + 1
                logger.info("Resuming from epoch {} (extracted from filename)".format(start_epoch))
            else:
                logger.warning("Could not determine epoch from checkpoint filename, starting from epoch 1")
            
            logger.warning("Note: Optimizer and scheduler states are not available. "
                          "Training will continue but may have a brief adjustment period.")

    do_multi_scene_train(cfg,
                         model,
                         center_criterion,
                         train_loader,
                         val_loader_dict,
                         optimizer,
                         optimizer_center,
                         scheduler,
                         loss_func,
                         len_query_list,
                         combine_dataset,
                         args.local_rank,
                         start_epoch)
