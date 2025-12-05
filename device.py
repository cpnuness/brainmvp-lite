import torch


def get_device():
    if torch.backends.mps.is_available():
        print('🔋 Rodando em MPS (Metal / Apple Silicon)')
        return torch.device('mps')
    elif torch.cuda.is_available():
        print('🚀 Rodando em GPU CUDA')
        return torch.device('cuda')
    else:
        print('⚠️ Rodando em CPU')
        return torch.device('cpu')
