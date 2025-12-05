import nibabel as nib
import numpy as np
import torch
from skimage.transform import resize

from device import get_device
from model import BrainMVPLiteM1


def load_nifti_slice(path, slice_idx, img_size=64):
    img = nib.load(path)
    arr = img.get_fdata(dtype=np.float32)
    sl = arr[:, :, slice_idx]
    # normalize
    sl = np.nan_to_num(sl)
    sl = (sl - sl.mean()) / (sl.std() + 1e-8)
    sl = resize(sl, (img_size, img_size), anti_aliasing=True)
    sl = sl.astype(np.float32)
    sl = np.expand_dims(sl, 0)  # C,H,W
    sl = np.expand_dims(sl, 0)  # B,C,H,W
    return torch.from_numpy(sl)


def run_inference(ckpt_path, t1_path, flair_path, slice_idx=30, img_size=64):
    device = get_device()
    model = BrainMVPLiteM1().to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    t1 = load_nifti_slice(t1_path, slice_idx, img_size).to(device)
    flair = load_nifti_slice(flair_path, slice_idx, img_size).to(device)
    with torch.no_grad():
        recon_modal, recon_temp, emb_modal, emb_temp = model(t1, flair)
    recon = recon_modal.squeeze().cpu().numpy()
    return recon


if __name__ == '__main__':
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--t1', required=True)
    p.add_argument('--flair', required=True)
    p.add_argument('--slice', type=int, default=30)
    p.add_argument('--out', type=str, default='recon.png')
    args = p.parse_args()
    recon = run_inference(args.ckpt, args.t1, args.flair, slice_idx=args.slice)
    import matplotlib.pyplot as plt

    plt.imsave(args.out, recon, cmap='gray')
    print('Recon salva em', args.out)
