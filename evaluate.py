import argparse

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import SliceDatasetM1
from device import get_device
from model import BrainMVPLiteM1

try:
    from pytorch_msssim import ssim as pssim

    HAVE_PMS = True
except Exception:
    HAVE_PMS = False
    try:
        from skimage.metrics import structural_similarity as sk_ssim

        HAVE_SKSSIM = True
    except Exception:
        HAVE_SKSSIM = False


def compute_psnr_from_mse(mse, max_val=1.0):
    mse = float(mse)
    if mse <= 0:
        return float('inf')
    return 20.0 * np.log10(max_val / np.sqrt(mse))


def evaluate_checkpoint(
    model_path,
    data_root,
    modalities,
    target_modality='T1',
    template_dir='templates',
    batch_size=4,
    img_size=64,
    device_type=None,
    use_recon='modal',
):  # 'modal' ou 'template'
    device = get_device() if device_type is None else torch.device(device_type)
    print('Device:', device)

    # Dataset de avaliação: importante mask_ratio=0 para não mascarar as entradas
    ds = SliceDatasetM1(
        data_root,
        modalities=modalities,
        target_modality=target_modality,
        template_dir=template_dir,
        img_size=img_size,
        mask_ratio=0.0,  # sem máscara na avaliação
        max_slices_per_patient=None,  # avalia todas as slices
    )

    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=False,
    )

    model = BrainMVPLiteM1(proj_dim=128).to(device)
    ckpt = torch.load(model_path, map_location=device)
    # aceita checkpoints que contenham 'state_dict' ou que sejam direto state_dict
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        model.load_state_dict(ckpt['state_dict'])
    else:
        model.load_state_dict(ckpt)
    model.eval()

    mses = []
    maes = []
    psnrs = []
    ssims = []

    use_pssim = HAVE_PMS
    use_skssim = (not HAVE_PMS) and HAVE_SKSSIM

    if not use_pssim and not use_skssim:
        print(
            'Aviso: não foi encontrada implementação de SSIM (pytorch_msssim '
            'ou scikit-image). SSIM será pulado.'
        )
    else:
        print(f'SSIM backend: {"pytorch_msssim" if use_pssim else "skimage"}')

    print(f'Iniciando avaliação em {len(ds)} slices (loader batches: {len(loader)})')

    with torch.no_grad():
        for batch in tqdm(loader):
            target = batch['target'].to(device)  # (B,1,H,W)
            input_modal = batch['input_modal'].to(device)  # (B,1,H,W)
            input_template = batch['input_template'].to(device)

            # forward
            recon_modal, recon_temp, emb_modal, emb_temp = model(
                input_modal,
                input_template,
            )

            # escolha da predição para avaliação
            if use_recon == 'modal':
                pred = recon_modal
            else:
                pred = recon_temp

            # garantir float32 para métricas
            pred = pred.to(torch.float32)
            target = target.to(torch.float32)

            # MSE e MAE (média por batch)
            batch_mse = F.mse_loss(pred, target, reduction='mean').item()
            batch_mae = torch.mean(torch.abs(pred - target)).item()
            batch_psnr = compute_psnr_from_mse(batch_mse, max_val=1.0)

            mses.append(batch_mse)
            maes.append(batch_mae)
            psnrs.append(batch_psnr)

            # SSIM:
            if use_pssim:
                # pytorch_msssim espera entrada em float range [0,1] (seu decoder tem Sigmoid)
                # retorna média sobre batch
                s = pssim(pred, target, data_range=1.0, size_average=True).item()
                ssims.append(s)
            elif use_skssim:
                # fallback — calcular SSIM por slice (em numpy) e média por batch
                b = pred.shape[0]
                svals = []
                pred_np = pred.cpu().numpy()
                targ_np = target.cpu().numpy()
                for i in range(b):
                    # arrays 2D: (H,W)
                    im1 = np.squeeze(pred_np[i])
                    im2 = np.squeeze(targ_np[i])
                    try:
                        s = sk_ssim(im1, im2, data_range=im1.max() - im1.min())
                    except Exception:
                        s = 0.0
                    svals.append(s)
                ssims.append(float(np.mean(svals)))

    mean_mse = float(np.mean(mses)) if len(mses) > 0 else float('nan')
    mean_mae = float(np.mean(maes)) if len(maes) > 0 else float('nan')
    mean_psnr = float(np.mean(psnrs)) if len(psnrs) > 0 else float('nan')
    mean_ssim = float(np.mean(ssims)) if len(ssims) > 0 else float('nan')

    results = {
        'mse': mean_mse,
        'mae': mean_mae,
        'psnr_db': mean_psnr,
        'ssim': mean_ssim,
        'slices_evaluated': len(ds),
    }

    return results


def print_results(results):
    print('\n===== RESULTADOS =====')
    print(f'Slices avaliadas: {results.get("slices_evaluated", "N/A")}')
    print(f'MSE médio : {results["mse"]:.6f}')
    print(f'MAE médio : {results["mae"]:.6f}')
    print(f'PSNR médio: {results["psnr_db"]:.3f} dB')
    if not np.isnan(results['ssim']):
        print(f'SSIM médio: {results["ssim"]:.4f}')
    else:
        print('SSIM: não calculado (falta dependencia)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Avaliar BrainMVP-Lite (M1)')
    parser.add_argument(
        '--model_path',
        type=str,
        required=True,
        help='checkpoint (.pth) do modelo',
    )
    parser.add_argument(
        '--data_root',
        type=str,
        required=True,
        help='pasta com dataset (BIDS ou patient/*)',
    )
    parser.add_argument(
        '--modalities',
        nargs='+',
        default=['T1', 'FLAIR'],
    )
    parser.add_argument(
        '--target_modality',
        type=str,
        default='T1',
    )
    parser.add_argument('--template_dir', type=str, default='templates')
    parser.add_argument('--img_size', type=int, default=64)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='forçar device: mps|cuda|cpu (opcional)',
    )
    parser.add_argument(
        '--use_recon',
        choices=['modal', 'template'],
        default='modal',
        help='usar recon_modal (padrão) ou recon_template para avaliação',
    )
    args = parser.parse_args()

    res = evaluate_checkpoint(
        model_path=args.model_path,
        data_root=args.data_root,
        modalities=args.modalities,
        target_modality=args.target_modality,
        template_dir=args.template_dir,
        batch_size=args.batch_size,
        img_size=args.img_size,
        device_type=args.device,
        use_recon=args.use_recon,
    )
    print_results(res)
