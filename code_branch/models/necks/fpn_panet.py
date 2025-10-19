import torch.nn as nn

class SimpleFPN(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.lateral = nn.ModuleList([nn.Conv2d(c, o, 1) for c,o in zip(in_channels, out_channels)])
        self.output  = nn.ModuleList([nn.Conv2d(o, o, 3, padding=1) for o in out_channels])
    def forward(self, feats):
        c3, c4, c5 = feats
        p5 = self.lateral[2](c5)
        p4 = self.lateral[1](c4) + nn.functional.interpolate(p5, scale_factor=2, mode='nearest')
        p3 = self.lateral[0](c3) + nn.functional.interpolate(p4, scale_factor=2, mode='nearest')
        p3 = self.output[0](p3); p4 = self.output[1](p4); p5 = self.output[2](p5)
        return [p3, p4, p5]