"""ImageNet normalization and inference for aligned uint8 patches."""

import numpy as np
import torch

from lung_wsi_mil.augmentation.data_augmentations import IMAGENET_MEAN, IMAGENET_STD


@torch.inference_mode()
def encode_rgb(model, images, device):
    rgb = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous().float().div_(255)
    mean = rgb.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = rgb.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    embeddings, _ = model(rgb.sub_(mean).div_(std).to(device))
    result = embeddings.cpu().numpy()
    if result.shape != (len(images), 1024) or result.dtype != np.float32:
        raise ValueError("KimiaNet must return float32 [N,1024] embeddings.")
    if not np.isfinite(result).all():
        raise ValueError("KimiaNet returned nonfinite embeddings.")
    return result
