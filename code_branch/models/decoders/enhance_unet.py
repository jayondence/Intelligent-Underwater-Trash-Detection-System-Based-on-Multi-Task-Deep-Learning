import torch.nn as nn

class DoubleConv(nn.Sequential):
    def __init__(self, in_ch, out_ch):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.ReLU(inplace=True)
        )

class SimpleUNet(nn.Module):
    def __init__(self, in_ch=3, base_ch=64):
        super().__init__()
        self.enc1 = DoubleConv(in_ch, base_ch)
        self.pool = nn.MaxPool2d(2)
        self.enc2 = DoubleConv(base_ch, base_ch*2)
        self.enc3 = DoubleConv(base_ch*2, base_ch*4)
        self.up2  = nn.ConvTranspose2d(base_ch*4, base_ch*2, 2, stride=2)
        self.dec2 = DoubleConv(base_ch*4, base_ch*2)
        self.up1  = nn.ConvTranspose2d(base_ch*2, base_ch, 2, stride=2)
        self.dec1 = DoubleConv(base_ch*2, base_ch)
        self.out  = nn.Conv2d(base_ch, 3, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.up2(e3)
        d2 = self.dec2(nn.functional.pad(d2, (0,0,0,0)) if d2.shape[-2:]==e2.shape[-2:] else d2)  # 简化
        d2 = self.dec2(nn.functional.interpolate(d2, size=e2.shape[-2:], mode='nearest'))
        d1 = self.up1(d2)
        d1 = self.dec1(nn.functional.interpolate(d1, size=e1.shape[-2:], mode='nearest'))
        out = self.out(d1)
        return out.clamp(0,1)