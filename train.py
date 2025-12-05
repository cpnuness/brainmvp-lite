import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import SliceDatasetM1
from device import get_device
from model import BrainMVPLiteM1


def nt_xent(z1, z2, temp=0.1):
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    B = z1.size(0)
    z = torch.cat([z1, z2], dim=0)
    sim = torch.matmul(z, z.T) / temp
    mask = (~torch.eye(2 * B, dtype=torch.bool)).to(z.device)
    exp_sim = torch.exp(sim) * mask.float()
    positives = torch.exp((z1 * z2).sum(dim=1) / temp)
    denom1 = exp_sim[:B].sum(dim=1)
    denom2 = exp_sim[B:].sum(dim=1)
    loss1 = -torch.log(positives / (denom1 + 1e-8))
    loss2 = -torch.log(positives / (denom2 + 1e-8))
    return (loss1 + loss2).mean()


def save_sample(batch, recon_modal, recon_temp, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(
        out_path,
        target=batch['target'].cpu().numpy(),
        input_modal=batch['input_modal'].cpu().numpy(),
        input_template=batch['input_template'].cpu().numpy(),
        recon_modal=recon_modal.cpu().detach().numpy(),
        recon_template=recon_temp.cpu().detach().numpy(),
    )


def train(args):
    device = get_device()
    print('Device:', device)
    if device.type == 'mps':
        torch.set_float32_matmul_precision('medium')

    ds = SliceDatasetM1(
        args.data_root,
        modalities=args.modalities,
        target_modality=args.target_modality,
        template_dir=args.template_dir,
        img_size=args.img_size,
        mask_ratio=args.mask_ratio,
        max_slices_per_patient=args.max_slices,
    )
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=False
    )

    model = BrainMVPLiteM1(proj_dim=args.proj_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        pbar = tqdm(loader, desc=f'Epoch {epoch}')
        for batch in pbar:
            target = batch['target'].to(device)
            input_modal = batch['input_modal'].to(device)
            input_template = batch['input_template'].to(device)

            if device.type == 'mps':
                with torch.autocast(device_type='mps', dtype=torch.float16):
                    recon_modal, recon_temp, emb_modal, emb_temp = model(
                        input_modal, input_template
                    )
                    recon_modal = recon_modal.to(torch.float32)
                    recon_temp = recon_temp.to(torch.float32)
                    l_rec = F.mse_loss(recon_modal, target)
                    l_md = F.mse_loss(recon_temp, target)
                    l_cl = nt_xent(emb_modal, emb_temp, temp=args.temperature)
                    loss = l_rec + args.lambda_md * l_md + args.lambda_cl * l_cl
            else:
                recon_modal, recon_temp, emb_modal, emb_temp = model(
                    input_modal, input_template
                )
                l_rec = F.mse_loss(recon_modal, target)
                l_md = F.mse_loss(recon_temp, target)
                l_cl = nt_xent(emb_modal, emb_temp, temp=args.temperature)
                loss = l_rec + args.lambda_md * l_md + args.lambda_cl * l_cl

            opt.zero_grad()
            loss.backward()
            opt.step()

            epoch_loss += loss.item()
            pbar.set_postfix({'loss': f'{epoch_loss / (pbar.n + 1):.5f}'})

        print(f'Epoch {epoch} finalizada — loss média {epoch_loss / len(loader):.6f}')

        if epoch % args.save_every == 0 or epoch == args.epochs:
            os.makedirs(args.ckpt_dir, exist_ok=True)
            ckpt_path = os.path.join(args.ckpt_dir, f'ckpt_epoch{epoch}.pth')
            torch.save(
                {
                    'epoch': epoch,
                    'state_dict': model.state_dict(),
                    'opt': opt.state_dict(),
                },
                ckpt_path,
            )
            print('Checkpoint salvo:', ckpt_path)

        if args.save_samples:
            os.makedirs(args.sample_dir, exist_ok=True)
            outp = os.path.join(args.sample_dir, f'epoch{epoch}_sample.npz')
            save_sample(batch, recon_modal.cpu(), recon_temp.cpu(), outp)

    print('Treinamento finalizado.')


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, required=True)
    parser.add_argument('--modalities', nargs='+', default=['T1', 'FLAIR'])
    parser.add_argument('--target_modality', type=str, default='T1')
    parser.add_argument('--template_dir', type=str, default='templates')
    parser.add_argument('--img_size', type=int, default=64)
    parser.add_argument('--mask_ratio', type=float, default=0.5)
    parser.add_argument('--max_slices', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--wd', type=float, default=1e-5)
    parser.add_argument('--proj_dim', type=int, default=128)
    parser.add_argument('--temperature', type=float, default=0.1)
    parser.add_argument('--lambda_md', type=float, default=1.0)
    parser.add_argument('--lambda_cl', type=float, default=0.5)
    parser.add_argument('--save_every', type=int, default=10)
    parser.add_argument('--ckpt_dir', type=str, default='checkpoints')
    parser.add_argument('--save_samples', action='store_true')
    parser.add_argument('--sample_dir', type=str, default='samples')
    args = parser.parse_args()
    train(args)
