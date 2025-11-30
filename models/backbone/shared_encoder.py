import torch
import torch.nn as nn
from typing import Dict, List, Optional

class ConvBNAct(nn.Module):
    def __init__(self, in_channels, out_channels, k=1, s=1, p=None, g=1, act=True):
        super().__init__()
        if p is None:
            p = (k - 1) // 2
            self.conv = nn.Conv2d(in_channels, out_channels, k, s, p, groups=g, bias=False)
            self.bn = nn.BatchNorm2d(out_channels)
            self.act = nn.SiLU(inplace=True) if act else nn.Identity()
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))
    
class EELANBlock(nn.Module):
    def __init__(self, in_concat_channels: int, c1x1: int, c3x3: int, out_channels: int):
        super().__init__()
        self.branch1 = ConvBNAct(in_concat_channels, c1x1, k=1, s=1)
        self.branch2 = ConvBNAct(in_concat_channels, c1x1, k=1, s=1)
        self.conv3x3_1 = ConvBNAct(in_concat_channels, c3x3, k=3, s=1)
        self.conv3x3_2 = ConvBNAct(c3x3, c3x3, k=3, s=1)
        self.conv3x3_3 = ConvBNAct(c3x3, c3x3, k=3, s=1)
        self.conv3x3_4 = ConvBNAct(c3x3, c3x3, k=3, s=1)
        self.conv_out = ConvBNAct(2 * c1x1 + 4 * c3x3, out_channels, k=1, s=1)
    def forward(self, x):
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        s1 = self.conv3x3_1(x)
        s2 = self.conv3x3_2(s1)
        s3 = self.conv3x3_3(s2)
        s4 = self.conv3x3_4(s3)
        y = torch.cat([b1, b2, s1, s2, s3, s4], dim=1)
        y = self.conv_out(y)
        return y

class DownSample(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = ConvBNAct(in_ch, out_ch, k=3, s=2)
    def forward(self, x):
        return self.conv(x)
    

class YoloV7Backbone(nn.Module):
    """
    YOLOv7 风格骨干，输出：
    - c1: [B, 256, H/4, W/4] (供增强头 skip 使用)
    - c2: [B, 512, H/8, W/8] (neck 输入 1)
    - c3: [B, 1024, H/16, W/16] (neck 输入 2)
    - c4: [B, 2048, H/32, W/32] (neck 输入 3；neck 内部接 SPPCSPC)
    """
    def __init__(self, freeze_stages: Optional[List[int]] = None, in_channels: int = 3):
        super().__init__()
        # Stem：降采样到 H/2
        self.stem = ConvBNAct(in_channels, 64, k=3, s=2) # -> [B,64,H/2,W/2]
        self.stem2 = ConvBNAct(64, 64, k=3, s=1) # -> [B,64,H/2,W/2]

    
        # Stage1: H/2 -> H/4, 通道 256，输出 c1
        self.s1_down = DownSample(64, 256)                   # -> [B,256,H/4,W/4]
        self.s1 = EELANBlock(in_concat_channels=256, c1x1=128, c3x3=64, out_channels=256)

        # Stage2: H/4 -> H/8, 通道 512，输出 c2
        self.s2_down = DownSample(256, 512)                  # -> [B,512,H/8,W/8]
        self.s2 = EELANBlock(in_concat_channels=512, c1x1=256, c3x3=128, out_channels=512)

        # Stage3: H/8 -> H/16, 通道 1024，输出 c3
        self.s3_down = DownSample(512, 1024)                 # -> [B,1024,H/16,W/16]
        self.s3 = EELANBlock(in_concat_channels=1024, c1x1=512, c3x3=256, out_channels=1024)

        # Stage4: H/16 -> H/32, 通道 2048，输出 c4
        self.s4_down = DownSample(1024, 2048)                # -> [B,2048,H/32,W/32]
        self.s4 = EELANBlock(in_concat_channels=2048, c1x1=1024, c3x3=512, out_channels=2048)

        # 冻结策略
        if freeze_stages:
            self._freeze_stages(freeze_stages)

        self._freeze_info = freeze_stages if freeze_stages else []

    def _freeze_stages(self, stages: List[int]):
        stage_map = {
            1: [self.s1_down, self.s1],
            2: [self.s2_down, self.s2],
            3: [self.s3_down, self.s3],
            4: [self.s4_down, self.s4],
        }
        for s in stages:
            if s in stage_map:
                for m in stage_map[s]:
                    for p in m.parameters():
                        p.requires_grad = False
                print(f"  - 冻结 Stage{s}")

    def unfreeze_all(self):
        for p in self.parameters():
            p.requires_grad = True
        self._freeze_info = []

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.stem(x)     # [B,64,H/2,W/2]
        x = self.stem2(x)    # [B,64,H/2,W/2]

        c1 = self.s1(self.s1_down(x))     # [B,256,H/4,W/4]
        c2 = self.s2(self.s2_down(c1))    # [B,512,H/8,W/8]
        c3 = self.s3(self.s3_down(c2))    # [B,1024,H/16,W/16]
        c4 = self.s4(self.s4_down(c3))    # [B,2048,H/32,W/32]

        return {'c1': c1, 'c2': c2, 'c3': c3, 'c4': c4}

    def get_output_channels(self) -> Dict[str, int]:
        return {'c1': 256, 'c2': 512, 'c3': 1024, 'c4': 2048}

    def get_output_shapes(self, input_shape: tuple) -> Dict[str, tuple]:
        if len(input_shape) == 3:
            C, H, W = input_shape
            B = 1
        else:
            B, C, H, W = input_shape
        return {
            'c1': (B, 256, H // 4, W // 4),
            'c2': (B, 512, H // 8, W // 8),
            'c3': (B, 1024, H // 16, W // 16),
            'c4': (B, 2048, H // 32, W // 32),
        }
    

    def get_freeze_info(self) -> List[int]:
        return self._freeze_info.copy()
