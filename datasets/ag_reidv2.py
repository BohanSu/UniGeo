import os
import os.path as osp
import glob
import re
from .bases import BaseImageDataset


class AGReIDv2(BaseImageDataset):
    """
    AG-ReID.v2 空地场景数据集
    目录结构示例：
        root/
          train_all/P0001T02220A1/*.jpg
          query/P0001T03220A1/*.jpg
          gallery/P0001T03220A1/*.jpg

    文件名示例：
        P0001T02220A1C0F00181.jpg
        --------pid------CcamFframe
    我们将同一 Pxxxx 视为同一行人 ID，C 后面的数字视作相机 ID。
    """

    def __init__(self, root: str = "", verbose: bool = True, pid_begin: int = 0, **kwargs):
        super(AGReIDv2, self).__init__()
        self.dataset_dir = root
        self.pid_begin = pid_begin

        self.train_dir = osp.join(self.dataset_dir, "train_all")
        self.query_dir = osp.join(self.dataset_dir, "query")
        self.gallery_dir = osp.join(self.dataset_dir, "gallery")

        self._check_before_run()

        train = self._process_dir(self.train_dir, relabel=True)
        query = self._process_dir(self.query_dir, relabel=False)
        gallery = self._process_dir(self.gallery_dir, relabel=False)

        if verbose:
            print("=> AG-ReID.v2 loaded")
            self.print_dataset_statistics(train, query, gallery)

        self.train = train
        self.query = query
        self.gallery = gallery

        self.num_train_pids, self.num_train_imgs, self.num_train_cams, self.num_train_vids = self.get_imagedata_info(
            self.train
        )
        self.num_query_pids, self.num_query_imgs, self.num_query_cams, self.num_query_vids = self.get_imagedata_info(
            self.query
        )
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams, self.num_gallery_vids = (
            self.get_imagedata_info(self.gallery)
        )

    def _check_before_run(self):
        if not osp.exists(self.dataset_dir):
            raise RuntimeError("'{}' is not available".format(self.dataset_dir))
        if not osp.exists(self.train_dir):
            raise RuntimeError("'{}' is not available".format(self.train_dir))
        if not osp.exists(self.query_dir):
            raise RuntimeError("'{}' is not available".format(self.query_dir))
        if not osp.exists(self.gallery_dir):
            raise RuntimeError("'{}' is not available".format(self.gallery_dir))

    def _process_dir(self, dir_path: str, relabel: bool = False):
        img_paths = glob.glob(osp.join(dir_path, '**/*.jpg'), recursive=True)
        pattern_pid = re.compile(r'P([-\d]+)T([-\d]+)A([-\d]+)')
        pattern_camid = re.compile(r'C([-\d]+)F([-\d]+)')

        pid_container = set()
        for img_path in img_paths:
            fname = osp.split(img_path)[-1]
            pid_part1, pid_part2, pid_part3 = pattern_pid.search(fname).groups()
            pid = int(pid_part1 + pid_part2 + pid_part3)
            pid_container.add(pid)
        pid2label = {pid: label for label, pid in enumerate(sorted(pid_container))}

        dataset = []
        for img_path in img_paths:
            fname = osp.split(img_path)[-1]
            pid_part1, pid_part2, pid_part3 = pattern_pid.search(fname).groups()
            pid = int(pid_part1 + pid_part2 + pid_part3)
            camid, frameid = pattern_camid.search(fname).groups()
            camid = int(camid)
            if relabel: 
                pid = pid2label[pid]
            dataset.append((img_path, self.pid_begin + pid, camid, 1))

        return dataset