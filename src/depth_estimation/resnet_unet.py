import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18, ResNet18_Weights
from .model import double_conv

class ResNetUNet(nn.Module):
    """Frozen ImageNet encoder, trainable multiscale U-Net decoder."""
    def __init__(self, pretrained=False):
        super().__init__()
        r = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)
        self.stages = nn.ModuleList([nn.Sequential(r.maxpool, r.layer1), r.layer2, r.layer3, r.layer4])
        self.bottleneck = double_conv(512, 64)
        self.blocks = nn.ModuleList(double_conv(c, k) for c,k in
                                    [(64+256+2,64),(64+128+2,48),(48+64+2,32),(32+64+2,16)])
        self.head = nn.Conv2d(16, 1, 1)
        self.register_buffer("mean", torch.tensor([0.485,0.456,0.406])[None,:,None,None])
        self.register_buffer("std", torch.tensor([0.229,0.224,0.225])[None,:,None,None])
        self.stem.requires_grad_(False)
        self.stages.requires_grad_(False)

    def encode(self, x):
        features = [self.stem((x - self.mean) / self.std)]
        for stage in self.stages:
            features.append(stage(features[-1]))
        return features

    def decode(self, features, size):
        x = self.bottleneck(features[-1])
        for skip, block in zip(reversed(features[:-1]), self.blocks):
            h,w = skip.shape[-2:]
            yy,xx = torch.meshgrid(torch.linspace(-1,1,h,device=x.device),
                                    torch.linspace(-1,1,w,device=x.device),indexing="ij")
            coords=torch.stack([yy,xx])[None].expand(len(x),-1,-1,-1)
            x=F.interpolate(x,size=(h,w),mode="bilinear",align_corners=False)
            x=block(torch.cat([x,skip,coords],1).contiguous(memory_format=torch.channels_last))
        return F.interpolate(self.head(x),size=size,mode="bilinear",align_corners=False).sigmoid()

    def forward(self,x):
        return self.decode(self.encode(x),x.shape[-2:])
