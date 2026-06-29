import logging
import os
import sys
import os.path as osp


def setup_logger(name, save_dir, if_train, file_name=None, append=False):
    """
    Setup logger for training or testing
    
    Args:
        name: logger name
        save_dir: directory to save log file
        if_train: whether this is for training
        file_name: log file name (default: train_log.txt or test_log.txt)
        append: if True, append to existing log file; if False, overwrite
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    if not logger.handlers:
        ch = logging.StreamHandler(stream=sys.stdout)
        ch.setLevel(logging.DEBUG)
        formatter = logging.Formatter("%(asctime)s %(name)s %(levelname)s: %(message)s")
        ch.setFormatter(formatter)
        logger.addHandler(ch)

        if save_dir:
            if not osp.exists(save_dir):
                os.makedirs(save_dir)
            if if_train:
                file_name = 'train_log.txt' if file_name is None else file_name
                log_path = os.path.join(save_dir, file_name)
                mode = 'a' if append else 'w'
                fh = logging.FileHandler(log_path, mode=mode)
            else:
                file_name = 'test_log.txt' if file_name is None else file_name
                fh = logging.FileHandler(os.path.join(save_dir, file_name), mode='w')
            fh.setLevel(logging.DEBUG)
            fh.setFormatter(formatter)
            logger.addHandler(fh)

    return logger
