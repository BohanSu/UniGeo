import torch
import random
import numpy as np
import torchvision.transforms as T
import torchvision.transforms.functional as F
from PIL import Image

class RectangularPatchDropout(object):
    """
    Randomly drops a rectangular patch from the image to simulate occlusion.
    Similar to RandomErasing but with different defaults tailored for ReID parts.
    """
    def __init__(self, probability=0.5, sl=0.02, sh=0.4, r1=0.3):
        self.probability = probability
        self.sl = sl
        self.sh = sh
        self.r1 = r1

    def __call__(self, img):
        if random.uniform(0, 1) >= self.probability:
            return img
        
        # img is expected to be a PIL Image or Tensor. 
        # If PIL, convert to numpy for manipulation or use PIL draw.
        # Assuming Tensor for efficiency if placed after ToTensor, 
        # but standard ReID pipeline often puts Erasing at the end (after Norm).
        # Here we implement for Tensor (C, H, W)
        
        if not isinstance(img, torch.Tensor):
            # Fallback for PIL (fill with gray)
            img_w, img_h = img.size
            area = img_w * img_h
            target_area = random.uniform(self.sl, self.sh) * area
            aspect_ratio = random.uniform(self.r1, 1 / self.r1)
            
            h = int(round((target_area * aspect_ratio) ** 0.5))
            w = int(round((target_area / aspect_ratio) ** 0.5))
            
            if w < img_w and h < img_h:
                x1 = random.randint(0, img_h - h)
                y1 = random.randint(0, img_w - w)
                
                # Paste gray rectangle
                from PIL import ImageDraw
                draw = ImageDraw.Draw(img)
                draw.rectangle([y1, x1, y1+w, x1+h], fill=128)
            return img

        # Tensor implementation
        _, img_h, img_w = img.shape
        area = img_h * img_w
        
        target_area = random.uniform(self.sl, self.sh) * area
        aspect_ratio = random.uniform(self.r1, 1 / self.r1)

        h = int(round((target_area * aspect_ratio) ** 0.5))
        w = int(round((target_area / aspect_ratio) ** 0.5))

        if w < img_w and h < img_h:
            x1 = random.randint(0, img_h - h)
            y1 = random.randint(0, img_w - w)
            img[:, x1:x1+h, y1:y1+w] = 0.5 # Assuming normalized roughly to 0-1 or just gray
            # Ideally use mean, but 0.5 is a safe "gray" for normalized tensors often
        return img

class SMPLNoise(object):
    """
    Adds Gaussian noise to SMPL parameters to simulate estimation errors
    and improve robustness.
    """
    def __init__(self, std=0.01, prob=0.5):
        self.std = std
        self.prob = prob
        
    def __call__(self, smpl_params):
        if random.uniform(0, 1) >= self.prob:
            return smpl_params
        
        noise = torch.randn_like(smpl_params) * self.std
        return smpl_params + noise

class RandomPerspective(object):
    """
    Wrapper for torchvision RandomPerspective with ReID defaults
    """
    def __init__(self, distortion_scale=0.5, p=0.5):
        self.p = p
        self.distortion_scale = distortion_scale
        
    def __call__(self, img):
        if random.random() < self.p:
            width, height = img.size
            startpoints, endpoints = T.RandomPerspective.get_params(
                width, height, self.distortion_scale)
            return F.perspective(img, startpoints, endpoints, F.InterpolationMode.BICUBIC)
        return img
