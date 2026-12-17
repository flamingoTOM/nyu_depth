import torch
from torch import nn
from torch.nn import functional as F

def double_conv(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs), nn.ReLU(inplace=True),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs), nn.ReLU(inplace=True),
    )

class UNet(nn.Module):
    """Three skip connections and a bounded, single-channel regression head."""
    def __init__(self, channels):
        super().__init__()
        self.encoder = nn.ModuleList(double_conv(i, o) for i, o in zip([3, *channels], channels))
        self.decoder = nn.ModuleList(double_conv(deep + shallow, shallow)
                                     for deep, shallow in zip(channels[:0:-1], channels[-2::-1]))
        self.head = nn.Conv2d(channels[0], 1, 1)

    def forward(self, x):
        skips = []
        for block in self.encoder[:-1]:
            x = block(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.encoder[-1](x)
        for block, skip in zip(self.decoder, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat([skip, x], dim=1))
        return self.head(x).sigmoid()
