import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple

# ---------- 基础模块 ----------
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

class RepConv(nn.Module):
    # 简化版：训练时为普通3x3 ConvBNAct（可后续替换为真正重参数化实现）
    def __init__(self, in_channels, out_channels, k=3, s=1, p=None):
        super().__init__()
        if p is None: p = (k - 1) // 2
        self.conv = ConvBNAct(in_channels, out_channels, k=k, s=s, p=p)

    def forward(self, x):
        return self.conv(x)

class SPPCSPC(nn.Module):
    # YOLOv7风格的多尺度池化，输出通道为out_channels
    # 实现思路：先降维到mid，再做多尺度池化并concat，最后升维到out_channels
    def __init__(self, in_channels, out_channels, pool_sizes=(5, 9, 13)):
        super().__init__()
        mid = out_channels // 2
        self.conv1 = ConvBNAct(in_channels, mid, k=1, s=1)
        self.poolings = nn.ModuleList([nn.MaxPool2d(ps, stride=1, padding=ps // 2) for ps in pool_sizes])
        self.conv2 = ConvBNAct(mid * (len(pool_sizes) + 1), out_channels, k=1, s=1)

    def forward(self, x):
        x = self.conv1(x)
        feats = [x] + [pool(x) for pool in self.poolings]
        x = torch.cat(feats, dim=1)
        x = self.conv2(x)
        return x

class EELANBlock(nn.Module):
    """
    简化版 E-ELAN：两路1x1旁路 + 四次3x3连续卷积的主路，最后6路concat再1x1压缩。
    设计对齐你贴出的配置：
      - 两个1x1分支（各 c1x1）
      - 主路串联4个3x3（各 c3x3），逐次输出4个特征
      - 最终concat这6个特征，再用1x1压缩到 out_channels
    """
    def __init__(self, in_concat_channels: int, c1x1: int, c3x3: int, out_channels: int):
        super().__init__()
        # 两个1x1旁路（为了保证输入一致，使用同一个输入张量）
        self.branch1 = ConvBNAct(in_concat_channels, c1x1, k=1, s=1)
        self.branch2 = ConvBNAct(in_concat_channels, c1x1, k=1, s=1)
        # 主路：连续四个3x3
        self.conv3x3_1 = ConvBNAct(in_concat_channels, c3x3, k=3, s=1)
        self.conv3x3_2 = ConvBNAct(c3x3, c3x3, k=3, s=1)
        self.conv3x3_3 = ConvBNAct(c3x3, c3x3, k=3, s=1)
        self.conv3x3_4 = ConvBNAct(c3x3, c3x3, k=3, s=1)
        # 拼接后通道 = 2*c1x1 + 4*c3x3，再1x1压到 out_channels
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

# ---------- YOLOv7风格颈部 ----------
class YoloV7Neck(nn.Module):
    """
    适配 SharedEncoder(ResNet50) 的 PA-FPN + PAN + E-ELAN + SPPCSPC
    输入：c2(512, s=8), c3(1024, s=16), c4(2048, s=32)
    输出：P3(128, s=8), P4*(256, s=16), P5*(512, s=32)，以及检测前的3个stem
    """
    def __init__(self):
        super().__init__()
        # SPPCSPC on c4 -> P5 base (out=512)
        self.sppcspc = SPPCSPC(in_channels=2048, out_channels=512)

        # FPN: P5 -> P4
        self.p5_to_p4_reduce = ConvBNAct(512, 256, k=1, s=1)
        self.p5_to_p4_upsample = nn.Upsample(scale_factor=2, mode='nearest')
        self.c3_reduce = ConvBNAct(1024, 256, k=1, s=1)
        # concat后通道=256+256=512，进入E-ELAN（参数对齐配置）
        self.elan_p4 = EELANBlock(in_concat_channels=512, c1x1=256, c3x3=128, out_channels=256)  # 输出 P4=256

        # FPN: P4 -> P3
        self.p4_to_p3_reduce = ConvBNAct(256, 128, k=1, s=1)
        self.p4_to_p3_upsample = nn.Upsample(scale_factor=2, mode='nearest')
        self.c2_reduce = ConvBNAct(512, 128, k=1, s=1)
        self.elan_p3 = EELANBlock(in_concat_channels=256, c1x1=128, c3x3=64, out_channels=128)   # 输出 P3=128

        # PAN: P3 -> P4*
        # 双分支下采样：MaxPool分支 + Conv3x3 s=2分支
        self.p3_mp = nn.MaxPool2d(kernel_size=2, stride=2)  # s=8 -> s=16
        self.p3_mp_conv1x1 = ConvBNAct(128, 128, k=1, s=1)
        self.p3_ds_conv1x1 = ConvBNAct(128, 128, k=1, s=1)
        self.p3_ds_conv3x3s2 = ConvBNAct(128, 128, k=3, s=2)
        # 拼接再与P4（FPN输出）融合
        # concat: 128(mp) + 128(ds) + 256(P4) = 512
        self.elan_p4_star = EELANBlock(in_concat_channels=512, c1x1=256, c3x3=128, out_channels=256)  # 输出 P4*=256

        # PAN: P4* -> P5*
        self.p4_mp = nn.MaxPool2d(kernel_size=2, stride=2)  # s=16 -> s=32
        self.p4_mp_conv1x1 = ConvBNAct(256, 256, k=1, s=1)
        self.p4_ds_conv1x1 = ConvBNAct(256, 256, k=1, s=1)
        self.p4_ds_conv3x3s2 = ConvBNAct(256, 256, k=3, s=2)
        # concat: 256(mp) + 256(ds) + 512(P5 base) = 1024
        self.elan_p5_star = EELANBlock(in_concat_channels=1024, c1x1=512, c3x3=256, out_channels=512)  # 输出 P5*=512

        # 检测前的stem（RepConv）：与YOLOv7对齐
        self.stem_p3 = RepConv(128, 256, k=3, s=1)
        self.stem_p4 = RepConv(256, 512, k=3, s=1)
        self.stem_p5 = RepConv(512, 1024, k=3, s=1)

    def forward(self, features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        c2 = features['c2']  # [B, 512, H/8, W/8]
        c3 = features['c3']  # [B, 1024, H/16, W/16]
        c4 = features['c4']  # [B, 2048, H/32, W/32]

        # SPPCSPC on c4 -> P5 base
        p5_base = self.sppcspc(c4)  # [B, 512, H/32, W/32]

        # FPN: P5 -> P4
        p5_u = self.p5_to_p4_upsample(self.p5_to_p4_reduce(p5_base))  # [B, 256, H/16, W/16]
        c3_r = self.c3_reduce(c3)                                      # [B, 256, H/16, W/16]
        p4 = self.elan_p4(torch.cat([p5_u, c3_r], dim=1))              # [B, 256, H/16, W/16]

        # FPN: P4 -> P3
        p4_u = self.p4_to_p3_upsample(self.p4_to_p3_reduce(p4))        # [B, 128, H/8, W/8]
        c2_r = self.c2_reduce(c2)                                      # [B, 128, H/8, W/8]
        p3 = self.elan_p3(torch.cat([p4_u, c2_r], dim=1))              # [B, 128, H/8, W/8]

        # PAN: P3 -> P4*
        p3_mp = self.p3_mp_conv1x1(self.p3_mp(p3))                     # [B, 128, H/16, W/16]
        p3_ds = self.p3_ds_conv3x3s2(self.p3_ds_conv1x1(p3))           # [B, 128, H/16, W/16]
        p4_star = self.elan_p4_star(torch.cat([p3_mp, p3_ds, p4], dim=1))  # [B, 256, H/16, W/16]

        # PAN: P4* -> P5*
        p4_mp = self.p4_mp_conv1x1(self.p4_mp(p4_star))                # [B, 256, H/32, W/32]
        p4_ds = self.p4_ds_conv3x3s2(self.p4_ds_conv1x1(p4_star))      # [B, 256, H/32, W/32]
        p5_star = self.elan_p5_star(torch.cat([p4_mp, p4_ds, p5_base], dim=1))  # [B, 512, H/32, W/32]

        # stems
        p3_s = self.stem_p3(p3)                                        # [B, 256, H/8,  W/8]
        p4_s = self.stem_p4(p4_star)                                   # [B, 512, H/16, W/16]
        p5_s = self.stem_p5(p5_star)                                   # [B, 1024, H/32, W/32]

        return {"p3": p3_s, "p4": p4_s, "p5": p5_s}

# ---------- YOLOv7风格检测头 ----------
class YoloV7Head(nn.Module):
    """
    3尺度锚框式检测头。输出为列表[p3_out, p4_out, p5_out]，每个张量维度为 [B, A*(5+C), H, W]
    说明：
      - A: 每尺度锚数（默认3）
      - 5: (x, y, w, h, obj)
      - C: 类别数
    """
    def __init__(self, num_classes: int, num_anchors: int = 3, in_channels=(256,512,1024)):
        super().__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors
        self.out_ch_p3 = num_anchors * (num_classes + 5)
        self.out_ch_p4 = self.out_ch_p3
        self.out_ch_p5 = self.out_ch_p3

        ch_p3, ch_p4, ch_p5 = in_channels
        self.pred_p3 = nn.Conv2d(ch_p3, self.out_ch_p3, kernel_size=1, stride=1, padding=0)
        self.pred_p4 = nn.Conv2d(ch_p4, self.out_ch_p4, kernel_size=1, stride=1, padding=0)
        self.pred_p5 = nn.Conv2d(ch_p5, self.out_ch_p5, kernel_size=1, stride=1, padding=0)

        # 可选：在此处注册 anchors（训练时用于loss计算，推理时做解码）
        # 例如：self.register_buffer('anchors', torch.tensor([...], dtype=torch.float32))

    def forward(self, feats: Dict[str, torch.Tensor]) -> List[torch.Tensor]:
        p3, p4, p5 = feats["p3"], feats["p4"], feats["p5"]
        # print("DEBUG neck_head forward p3.shape", p3.shape)
        # print("DEBUG neck_head forward p4.shape", p4.shape)
        # print("DEBUG neck_head forward p5.shape", p5.shape)
        assert p3.dim()==4, f"p3 must be 4D but got {p3.shape}"
        out_p3 = self.pred_p3(p3)
        out_p4 = self.pred_p4(p4)
        out_p5 = self.pred_p5(p5)
        return [out_p3, out_p4, out_p5]

# ---------- 总模型封装 ----------
class YoloV7Detector(nn.Module):
    def __init__(self, shared_encoder: nn.Module, num_classes: int, freeze_encoder: bool = False):
        super().__init__()
        self.encoder = shared_encoder
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

        self.neck = YoloV7Neck()
        self.head = YoloV7Head(num_classes=num_classes, num_anchors=3)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        feats = self.encoder(x)               # {'c1','c2','c3','c4'}
        neck_out = self.neck(feats)           # {'p3','p4','p5'}
        preds = self.head(neck_out)           # list of 3 scales
        return preds
