import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np


def visualize_npz(npz_path, out_png=None, vmin=-2.5, vmax=2.5):
    data = np.load(npz_path)
    target = data['target'][0, 0]
    input_modal = data['input_modal'][0, 0]
    input_template = data['input_template'][0, 0]
    recon_modal = data['recon_modal'][0, 0]
    recon_template = data['recon_template'][0, 0]
    fig, axs = plt.subplots(1, 6, figsize=(12, 3))
    axs[0].imshow(target, cmap='gray', vmin=vmin, vmax=vmax)
    axs[0].set_title('target')
    axs[0].axis('off')
    axs[1].imshow(input_modal, cmap='gray', vmin=vmin, vmax=vmax)
    axs[1].set_title('input_modal')
    axs[1].axis('off')
    axs[2].imshow(input_template, cmap='gray', vmin=vmin, vmax=vmax)
    axs[2].set_title('input_template')
    axs[2].axis('off')
    axs[3].imshow(recon_modal, cmap='gray', vmin=vmin, vmax=vmax)
    axs[3].set_title('recon_modal')
    axs[3].axis('off')
    axs[4].imshow(recon_template, cmap='gray', vmin=vmin, vmax=vmax)
    axs[4].set_title('recon_template')
    axs[4].axis('off')
    axs[5].axis('off')
    plt.tight_layout()
    if out_png:
        os.makedirs(os.path.dirname(out_png), exist_ok=True)
        plt.savefig(out_png, dpi=150, bbox_inches='tight')
        print('Salvo:', out_png)
    else:
        plt.show()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--sample_dir', type=str, default='samples')
    p.add_argument('--out_dir', type=str, default='vis')
    args = p.parse_args()
    files = sorted(glob.glob(os.path.join(args.sample_dir, '*.npz')))
    for i, f in enumerate(files):
        visualize_npz(f, out_png=os.path.join(args.out_dir, f'vis_{i}.png'))
