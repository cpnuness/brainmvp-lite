import os
import random
from glob import glob

import nibabel as nib
import numpy as np
import torch
from skimage.transform import resize
from torch.utils.data import Dataset


def load_nifti(path):
    img = nib.load(path)
    arr = img.get_fdata(dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f'Arquivo NIfTI com shape inesperado: {arr.shape}')
    # assumimos formato (H,W,D)
    return arr


def extract_axial_slices(volume):
    H, W, D = volume.shape
    return [volume[:, :, i] for i in range(D)]


def normalize(slc):
    slc = np.nan_to_num(slc)
    m = slc.mean()
    s = slc.std()
    if s < 1e-6:
        return slc - m
    return (slc - m) / (s + 1e-8)


class SliceDatasetM1(Dataset):
    """Dataset de fatias 2D para M1:
    - data_root: pasta com subpastas por paciente ou arquivos por paciente
    - modalities: lista de strings p.ex. ['T1','FLAIR']
    - target_modality: modalidade alvo a ser reconstruída
    - template_dir: pasta com arquivos template_{mod}.npy (média) (opcional)
    - img_size: 64
    - max_slices_per_patient: para limitar memória/tempo; recomendado 30
    """

    def __init__(
        self,
        data_root,
        modalities,
        target_modality='T1',
        template_dir='templates',
        img_size=64,
        mask_ratio=0.5,
        max_slices_per_patient=30,
    ):
        super().__init__()
        self.data_root = data_root
        self.modalities = modalities
        self.target_modality = target_modality
        self.template_dir = template_dir
        self.img_size = int(img_size)
        self.mask_ratio = mask_ratio
        self.max_slices_per_patient = max_slices_per_patient

        # coletar pacientes (pasta raiz: aceita BIDS ou subpastas por paciente)
        patients = sorted(glob(os.path.join(data_root, '*')))
        self.entries = []  # cada entry: (patient_dir, slice_idx, available_mods)
        for p in patients:
            tfile = self._find_mod_file(p, target_modality)
            if tfile is None:
                continue
            try:
                vol = load_nifti(tfile)
            except Exception as e:
                print(f'Erro ao abrir {tfile}: {e}')
                continue
            D = vol.shape[2]
            indices = list(range(D))
            if self.max_slices_per_patient:
                indices = random.sample(indices, min(self.max_slices_per_patient, D))
            # verifica modalidades disponíveis
            available_mods = []
            for m in modalities:
                if m == target_modality:
                    continue
                if self._find_mod_file(p, m) is not None:
                    available_mods.append(m)
            if len(available_mods) == 0:
                continue
            for idx in indices:
                self.entries.append((p, idx, available_mods))
        print(f'Dataset contém {len(self.entries)} slices (target={target_modality})')

    def _find_mod_file(self, patient_dir, mod):
        """Busca recursivamente dentro do paciente arquivos contendo o nome da modalidade.
        Compatível com BIDS: sub-01/anat/sub-01_T1w.nii.gz etc.
        """
        patterns = [mod.lower(), (mod + 'w').lower(), (mod + '_').lower()]
        files = glob(os.path.join(patient_dir, '**', '*.nii*'), recursive=True)
        for f in files:
            fname = os.path.basename(f).lower()
            for p in patterns:
                if p in fname:
                    return f
        # fallback: também aceita arquivos diretamente em patient_dir with mod substring
        candidates = glob(os.path.join(patient_dir, f'*{mod}*.nii*')) + glob(
            os.path.join(patient_dir, f'{mod}.nii*')
        )
        if candidates:
            return candidates[0]
        return None

    def __len__(self):
        return len(self.entries)

    def random_patch(self, H, W, area_ratio):
        area = H * W
        target_area = max(1, int(area_ratio * area))
        ar = 0.5 + random.random() * 1.5
        h = int((target_area * ar) ** 0.5)
        w = int((target_area / ar) ** 0.5)
        h = max(4, min(h, H))
        w = max(4, min(w, W))
        top = random.randint(0, H - h)
        left = random.randint(0, W - w)
        return top, left, h, w

    def __getitem__(self, idx):
        p, sidx, available = self.entries[idx]
        tfile = self._find_mod_file(p, self.target_modality)
        vol_t = load_nifti(tfile)
        slt = extract_axial_slices(vol_t)[sidx]
        slt = normalize(slt)
        slt = resize(slt, (self.img_size, self.img_size), anti_aliasing=True)

        # escolher uma modalidade substituta aleatória
        other_mod = random.choice(available)
        ofile = self._find_mod_file(p, other_mod)
        vol_o = load_nifti(ofile)
        slo = extract_axial_slices(vol_o)[sidx]
        slo = normalize(slo)
        slo = resize(slo, (self.img_size, self.img_size), anti_aliasing=True)

        # carregar template (média) se existir
        tmpl_path = os.path.join(
            self.template_dir, f'template_{self.target_modality}.npy'
        )
        if os.path.exists(tmpl_path):
            templ = np.load(tmpl_path).astype(np.float32)
            # se template tiver shape diferente (ex: 128x128) redimensiona
            if templ.shape != (self.img_size, self.img_size):
                templ = resize(
                    templ, (self.img_size, self.img_size), anti_aliasing=True
                ).astype(np.float32)
        else:
            templ = np.zeros((self.img_size, self.img_size), dtype=np.float32)

        # criar patches mascarados
        top, left, h, w = self.random_patch(
            self.img_size, self.img_size, self.mask_ratio
        )
        input_modal = slt.copy()
        input_template = slt.copy()
        input_modal[top : top + h, left : left + w] = slo[
            top : top + h, left : left + w
        ]
        input_template[top : top + h, left : left + w] = templ[
            top : top + h, left : left + w
        ]

        # converter para tensor float32 (C,H,W)
        def to_tensor(x):
            x = np.asarray(x, dtype=np.float32)
            x = np.expand_dims(x, 0)
            return torch.from_numpy(x)

        return {
            'target': to_tensor(slt),
            'input_modal': to_tensor(input_modal),
            'input_template': to_tensor(input_template),
            'template': to_tensor(templ),
        }
