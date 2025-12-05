import torch.nn as nn
import torch.nn.functional as F
from torch.nn.functional import normalize
from torchvision import models


class ResNet18Encoder(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        # Use weights=None for portability; user can set pretrained=True if desired and has internet
        try:
            if pretrained:
                self.net = models.resnet18(weights='IMAGENET1K_V1')
            else:
                self.net = models.resnet18(weights=None)
        except Exception:
            # Fallback for older torchvision
            self.net = models.resnet18(pretrained=False)
        # adapt first conv to 1 channel (grayscale MRI slices)
        self.net.conv1 = nn.Conv2d(
            1, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        # remove final fc
        self.net.fc = nn.Identity()

    def forward(self, x):
        x = self.net.conv1(x)
        x = self.net.bn1(x)
        x = self.net.relu(x)
        x = self.net.maxpool(x)
        x = self.net.layer1(x)
        x = self.net.layer2(x)
        x = self.net.layer3(x)
        x = self.net.layer4(x)  # expected (B,512,4,4) for input 64x64
        fmap = x
        pooled = F.adaptive_avg_pool2d(x, (1, 1)).view(x.size(0), -1)  # (B,512)
        return fmap, pooled


class Decoder64(nn.Module):
    def __init__(self, in_ch=512, out_ch=1):
        super().__init__()
        # ConvTranspose sequence guaranteed to go 4->8->16->32->64
        self.net = nn.Sequential(
            nn.ConvTranspose2d(in_ch, 256, kernel_size=4, stride=2, padding=1),  # 4->8
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),  # 8->16
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # 16->32
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(
                64, out_ch, kernel_size=4, stride=2, padding=1
            ),  # 32->64
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


class ProjectionHead(nn.Module):
    def __init__(self, in_dim=512, proj_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.ReLU(inplace=True),
            nn.Linear(in_dim, proj_dim),
        )

    def forward(self, x):
        return self.net(x)


class BrainMVPLiteM1(nn.Module):
    def __init__(self, proj_dim=128, pretrained_encoder=False):
        super().__init__()
        self.force4 = nn.AdaptiveAvgPool2d((4, 4))
        self.encoder = ResNet18Encoder(pretrained=pretrained_encoder)
        self.decoder = Decoder64(in_ch=512, out_ch=1)
        self.proj = ProjectionHead(in_dim=512, proj_dim=proj_dim)

    def forward_once(self, x):
        fmap, pooled = self.encoder(x)
        fmap = self.force4(fmap)
        recon = self.decoder(fmap)  # expected (B,1,64,64)
        emb = normalize(self.proj(pooled), dim=1)
        return recon, emb

    def forward(self, x_modal, x_template):
        recon_modal, emb_modal = self.forward_once(x_modal)
        recon_temp, emb_temp = self.forward_once(x_template)
        return recon_modal, recon_temp, emb_modal, emb_temp
