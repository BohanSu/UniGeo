# encoding: utf-8
"""
@author:  liaoxingyu
@contact: sherlockliao01@gmail.com
"""
import torch.nn.functional as F
import logging
from .softmax_loss import CrossEntropyLabelSmooth
from .triplet_loss import TripletLoss
from .center_loss import CenterLoss
from .metric_learning import CircleLoss


def make_loss(cfg, num_classes, circle_loss=None):  # modified by gu
    sampler = cfg.DATALOADER.SAMPLER
    if cfg.MODEL.NAME == 'transformer':
        if 'small' in cfg.MODEL.TRANSFORMER_TYPE:
            feat_dim = 384
        else:
            feat_dim = 768
        if cfg.MODEL.USE_DUAL_STREAM:
            feat_dim *= 2
    else:
        feat_dim = 2048

    center_criterion = CenterLoss(num_classes=num_classes, feat_dim=feat_dim, use_gpu=True)  # center loss
    if 'triplet' in cfg.MODEL.METRIC_LOSS_TYPE:
        if cfg.MODEL.NO_MARGIN:
            triplet = TripletLoss()
            logging.getLogger("VersReID").info("using soft triplet loss for training")
        else:
            triplet = TripletLoss(cfg.SOLVER.MARGIN)  # triplet loss
            logging.getLogger("VersReID").info("using triplet loss with margin:{}".format(cfg.SOLVER.MARGIN))
    elif 'circle' in cfg.MODEL.METRIC_LOSS_TYPE:
        if circle_loss is None:
            circle_loss = CircleLoss(in_features=feat_dim, num_classes=num_classes)
        logging.getLogger("VersReID").info("using circle loss for training")
    else:
        logging.getLogger("VersReID").info('expected METRIC_LOSS_TYPE should be triplet or circle'
              'but got {}'.format(cfg.MODEL.METRIC_LOSS_TYPE))

    if cfg.MODEL.IF_LABELSMOOTH == 'on':
        xent = CrossEntropyLabelSmooth(num_classes=num_classes)
        logging.getLogger("VersReID").info("label smooth on, numclasses: {}".format(num_classes))

    if sampler == 'softmax':
        def loss_func(score, feat, target):
            return F.cross_entropy(score, target)

    elif cfg.DATALOADER.SAMPLER == 'softmax_triplet':
        def loss_func(score, feat, target, target_cam):
            if cfg.MODEL.METRIC_LOSS_TYPE == 'triplet':
                if cfg.MODEL.IF_LABELSMOOTH == 'on':
                    if isinstance(score, list):
                        ID_LOSS = [xent(scor, target) for scor in score[1:]]
                        ID_LOSS = sum(ID_LOSS) / len(ID_LOSS)
                        ID_LOSS = 0.5 * ID_LOSS + 0.5 * xent(score[0], target)
                    else:
                        ID_LOSS = xent(score, target)

                    if isinstance(feat, list):
                        TRI_LOSS = [triplet(feats, target)[0] for feats in feat[1:]]
                        TRI_LOSS = sum(TRI_LOSS) / len(TRI_LOSS)
                        TRI_LOSS = 0.5 * TRI_LOSS + 0.5 * triplet(feat[0], target)[0]
                    else:
                        TRI_LOSS = triplet(feat, target)[0]

                    return cfg.MODEL.ID_LOSS_WEIGHT * ID_LOSS + \
                           cfg.MODEL.TRIPLET_LOSS_WEIGHT * TRI_LOSS
                else:
                    if isinstance(score, list):
                        ID_LOSS = [F.cross_entropy(scor, target) for scor in score[1:]]
                        ID_LOSS = sum(ID_LOSS) / len(ID_LOSS)
                        ID_LOSS = 0.5 * ID_LOSS + 0.5 * F.cross_entropy(score[0], target)
                    else:
                        ID_LOSS = F.cross_entropy(score, target)

                    if isinstance(feat, list):
                        TRI_LOSS = [triplet(feats, target)[0] for feats in feat[1:]]
                        TRI_LOSS = sum(TRI_LOSS) / len(TRI_LOSS)
                        TRI_LOSS = 0.5 * TRI_LOSS + 0.5 * triplet(feat[0], target)[0]
                    else:
                        TRI_LOSS = triplet(feat, target)[0]

                    return cfg.MODEL.ID_LOSS_WEIGHT * ID_LOSS + \
                           cfg.MODEL.TRIPLET_LOSS_WEIGHT * TRI_LOSS
            elif cfg.MODEL.METRIC_LOSS_TYPE == 'circle':
                 if isinstance(score, list):
                     ID_LOSS = [F.cross_entropy(scor, target) for scor in score[1:]]
                     ID_LOSS = sum(ID_LOSS) / len(ID_LOSS)
                     ID_LOSS = 0.5 * ID_LOSS + 0.5 * F.cross_entropy(score[0], target)
                 else:
                     ID_LOSS = F.cross_entropy(score, target)

                 if isinstance(feat, list):
                     CIRCLE_LOSS = [F.cross_entropy(circle_loss(feats, target), target) for feats in feat[1:]]
                     CIRCLE_LOSS = sum(CIRCLE_LOSS) / len(CIRCLE_LOSS)
                     CIRCLE_LOSS = 0.5 * CIRCLE_LOSS + 0.5 * F.cross_entropy(circle_loss(feat[0], target), target)
                 else:
                     CIRCLE_LOSS = F.cross_entropy(circle_loss(feat, target), target)

                 return cfg.MODEL.ID_LOSS_WEIGHT * ID_LOSS + \
                        cfg.MODEL.TRIPLET_LOSS_WEIGHT * CIRCLE_LOSS  # Reuse weight param for circle loss
            else:
                logging.getLogger("VersReID").info('expected METRIC_LOSS_TYPE should be triplet'
                      'but got {}'.format(cfg.MODEL.METRIC_LOSS_TYPE))

    else:
        logging.getLogger("VersReID").info('expected sampler should be softmax, triplet, softmax_triplet or softmax_triplet_center'
              'but got {}'.format(cfg.DATALOADER.SAMPLER))
    
    # Check if circle_loss was initialized (it might be None if not using circle loss)
    if 'circle' in cfg.MODEL.METRIC_LOSS_TYPE:
         return loss_func, center_criterion, circle_loss
    else:
         return loss_func, center_criterion, None
