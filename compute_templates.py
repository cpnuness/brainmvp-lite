import argparse
import os
from glob import glob

import nibabel as nib
import numpy as np
from skimage.transform import resize
from tqdm import tqdm


def load_nifti(path):
    img = nib.load(path)
    arr = img.get_fdata(dtype=np.float32)
    if arr.ndim != 3:
        return None
    return arr


def extract_slices(vol):
    H, W, D = vol.shape
    return [vol[:, :, i] for i in range(D)]


def normalize(arr):
    arr = np.nan_to_num(arr)
    m = arr.mean()
    s = arr.std()
    if s < 1e-6:
        return arr - m
    return (arr - m) / (s + 1e-8)


def find_files_recursive(root, patterns):
    all_files = glob(os.path.join(root, '**', '*.nii*'), recursive=True)
    out = {k: [] for k in patterns}
    for f in all_files:
        fn = os.path.basename(f).lower()
        for k, pats in patterns.items():
            for p in pats:
                if p.lower() in fn:
                    out[k].append(f)
                    break
    return out


def compute_template(files, img_size=64):
    acc = []
    for f in tqdm(files):
        vol = load_nifti(f)
        if vol is None:
            continue
        for s in extract_slices(vol):
            s = normalize(s)
            s = resize(s, (img_size, img_size), anti_aliasing=True)
            acc.append(s.astype(np.float32))
    if len(acc) == 0:
        return None
    return np.mean(np.stack(acc, 0), axis=0)


def main(args):
    patterns = {}
    for m in args.modalities:
        patterns[m] = [m, m + 'w', m.lower(), m + '-t1']  # heurística simples

    found = find_files_recursive(args.data_root, patterns)
    os.makedirs(args.output_dir, exist_ok=True)
    for mod, files in found.items():
        print(f'Modalidade {mod}: {len(files)} arquivos encontrados')
        templ = compute_template(files, img_size=args.img_size)
        if templ is None:
            print(f'  Nenhuma slice útil para {mod}')
            continue
        outp = os.path.join(args.output_dir, f'template_{mod}.npy')
        np.save(outp, templ)
        print(f'  Salvo: {outp}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', required=True)
    parser.add_argument('--modalities', nargs='+', default=['T1', 'FLAIR'])
    parser.add_argument('--img_size', type=int, default=64)
    parser.add_argument('--output_dir', type=str, default='templates')
    args = parser.parse_args()
    main(args)
