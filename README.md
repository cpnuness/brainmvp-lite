# BrainMVP-Lite

Instruções rápidas:

1. Criar ambiente (conda ou pip)
2. Gerar templates:
   python compute_templates.py --data_root dataset --modalities T1 FLAIR --img_size 64 --output_dir templates
3. Treinar:
   python train.py --data_root dataset --modalities T1 FLAIR --target_modality T1 --img_size 64 --batch_size 2 --epochs 40 --save_samples
4. Visualizar métricas:
   python evaluate.py --model_path checkpoints/ckpt_epoch40.pth --data_root dataset --modalities T1 FLAIR --target_modality T1 --img_size 64
5. Visualizar amostras:
   python visualize.py --sample_dir samples --out_dir vis
6. Inferência:
   python inference.py --ckpt checkpoints/ckpt_epoch40.pth --t1 path_to_t1.nii.gz --flair path_to_flair.nii.gz --slice 30 --out recon.png
