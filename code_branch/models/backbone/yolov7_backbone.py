import torch.nn as nn

class ConvBNAct(nn.Sequential):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__(nn.Conv2d(in_ch, out_ch, k, s, p, bias=False),
                         nn.BatchNorm2d(out_ch),
                         nn.SiLU(inplace=True))

class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Sequential(ConvBNAct(3, 32, 3, 2, 1),
                                    ConvBNAct(32, 64, 3, 2, 1))
        self.layer2 = nn.Sequential(ConvBNAct(64, 128, 3, 2, 1))
        self.layer3 = nn.Sequential(ConvBNAct(128, 256, 3, 2, 1))
    def forward(self, x):
        f1 = self.layer1(x)  # 1/4
        f2 = self.layer2(f1) # 1/8
        f3 = self.layer3(f2) # 1/16
        return [f1, f2, f3]