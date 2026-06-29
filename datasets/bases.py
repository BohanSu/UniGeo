from PIL import Image, ImageFile
from torch.utils.data import Dataset
import os
import os.path as osp
import numpy as np
import torch

ImageFile.LOAD_TRUNCATED_IMAGES = True


def read_image(img_path):
    """Keep reading image until succeed.
    This can avoid IOError incurred by heavy IO process."""
    got_img = False
    if not osp.exists(img_path):
        raise IOError("{} does not exist".format(img_path))
    while not got_img:
        try:
            img = Image.open(img_path).convert('RGB')
            got_img = True
        except IOError:
            print("IOError incurred when reading '{}'. Will redo. Don't worry. Just chill.".format(img_path))
            pass
    return img


def infer_smpl_feature_path(img_path):
    img_path = osp.normpath(img_path)
    data_root = os.environ.get("VERSREID_DATA_ROOT")
    if data_root:
        data_root = osp.normpath(data_root)
        try:
            rel_path = osp.relpath(img_path, data_root)
            if not rel_path.startswith(".."):
                return osp.splitext(osp.join(data_root, "hmr2_features", rel_path))[0] + ".npy"
        except ValueError:
            pass

    marker = f"{os.sep}data{os.sep}"
    if marker in img_path:
        prefix, suffix = img_path.split(marker, 1)
        return osp.splitext(prefix + marker + osp.join("hmr2_features", suffix))[0] + ".npy"

    return osp.splitext(img_path)[0] + ".npy"


class BaseDataset(object):
    """
    Base class of reid dataset
    """

    def get_imagedata_info(self, data):
        pids, cams, tracks = [], [], []

        for _, pid, camid, trackid in data:
            pids += [pid]
            cams += [camid]
            tracks += [trackid]
        pids = set(pids)
        cams = set(cams)
        tracks = set(tracks)
        num_pids = len(pids)
        num_cams = len(cams)
        num_imgs = len(data)
        num_views = len(tracks)
        return num_pids, num_imgs, num_cams, num_views

    def print_dataset_statistics(self):
        raise NotImplementedError


class BaseImageDataset(BaseDataset):
    """
    Base class of image reid dataset
    """

    def print_dataset_statistics(self, train, query, gallery):
        num_train_pids, num_train_imgs, num_train_cams, num_train_views = self.get_imagedata_info(train)
        num_query_pids, num_query_imgs, num_query_cams, num_train_views = self.get_imagedata_info(query)
        num_gallery_pids, num_gallery_imgs, num_gallery_cams, num_train_views = self.get_imagedata_info(gallery)

        print("Dataset statistics:")
        print("  ----------------------------------------")
        print("  subset   | # ids | # images | # cameras")
        print("  ----------------------------------------")
        print("  train    | {:5d} | {:8d} | {:9d}".format(num_train_pids, num_train_imgs, num_train_cams))
        print("  query    | {:5d} | {:8d} | {:9d}".format(num_query_pids, num_query_imgs, num_query_cams))
        print("  gallery  | {:5d} | {:8d} | {:9d}".format(num_gallery_pids, num_gallery_imgs, num_gallery_cams))
        print("  ----------------------------------------")


class ImageDataset(Dataset):
    def __init__(self, dataset, transform=None, load_smpl=False):
        self.dataset = dataset
        self.transform = transform
        self.load_smpl = load_smpl

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        img_path, pid, camid, trackid = self.dataset[index]
        img = read_image(img_path)

        if self.transform is not None:
            img = self.transform(img)

        # Load SMPL params
        smpl_params = torch.zeros(82).float()
        if self.load_smpl:
            npy_path = infer_smpl_feature_path(img_path)
            
            if osp.exists(npy_path):
                try:
                    smpl_params_np = np.load(npy_path)
                    smpl_params = torch.from_numpy(smpl_params_np).float()
                except Exception:
                    pass

        return img, pid, camid, trackid, smpl_params, img_path.split('/')[-1]


class CombineImageDataset(Dataset):
    def __init__(self, dataset, transform=None, load_smpl=False, smpl_transform=None):
        self.dataset = dataset
        self.transform = transform
        self.load_smpl = load_smpl
        self.smpl_transform = smpl_transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        img_path, pid, camid, vid, datasetid = self.dataset[index]
        img = read_image(img_path)

        if self.transform is not None:
            img = self.transform(img)

        # Load SMPL params
        smpl_params = torch.zeros(82).float()
        if self.load_smpl:
            npy_path = infer_smpl_feature_path(img_path)
            
            if osp.exists(npy_path):
                try:
                    smpl_params_np = np.load(npy_path)
                    smpl_params = torch.from_numpy(smpl_params_np).float()
                except Exception:
                    pass
        
        if self.smpl_transform is not None:
            smpl_params = self.smpl_transform(smpl_params)

        return img, pid, camid, vid, datasetid, smpl_params, img_path.split('/')[-1]
