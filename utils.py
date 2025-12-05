from math import log10

import numpy as np
import torch.nn.functional as F


def mse(x, y):
    return F.mse_loss(x, y).item()


def mae(x, y):
    return F.l1_loss(x, y).item()


def psnr(x, y):
    mse_value = F.mse_loss(x, y).item()
    if mse_value == 0:
        return 100
    return 20 * log10(1.0 / np.sqrt(mse_value))


# SSIM simples (PyTorch)
def ssim(x, y):
    from pytorch_msssim import ssim as ssim_fn

    return ssim_fn(x, y, data_range=1.0).item()
