# 改进的增强器模块 - 轻量U-Net + PixelShuffle + 跳跃连接 + 感知损失
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torchvision import models as tvm
    from torchvision.models import VGG19_Weights
except Exception:
    tvm, VGG19_Weights = None, None


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=None, g=1):
        super().__init__()
        if p is None:
            p = (k - 1) // 2
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class ResBlock(nn.Module):
    """轻量残差块：Conv3x3-BN-ReLU-Conv3x3-BN + 残差"""
    def __init__(self, ch):
        super().__init__()
        self.conv1 = ConvBNReLU(ch, ch, k=3, s=1)
        self.conv2 = nn.Sequential(
            nn.Conv2d(ch, ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(ch)
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        y = self.conv1(x)
        y = self.conv2(y)
        return self.act(x + y)


class PSUpsample(nn.Module):
    """PixelShuffle 上采样块：Conv -> PixelShuffle -> BN -> ReLU"""
    def __init__(self, in_ch, out_ch, scale=2):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch * (scale ** 2), kernel_size=3, stride=1, padding=1, bias=True)
        self.ps = nn.PixelShuffle(scale)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.ps(x)
        x = self.bn(x)
        x = self.act(x)
        return x


class ImprovedEnhancer(nn.Module):
    """
    轻量U-Net风格增强头：
    - 输入：深层共享特征（建议 stride=8 的 p3 或 c2），以及可选浅层 skip（建议 c1，stride=4）
    - 上采样：PixelShuffle，默认进行3次（×8），从 stride=8 恢复到 stride=1（接近原图）
    - 跳跃连接：在第一次上采样后与 c1（stride=4）做 concat 融合
    - 输出：RGB增强图（0~1），可与原图进行残差融合
    """
    def __init__(
        self,
        in_channels=256,          # 输入深层特征通道：p3=256 或 c2=512
        base_channels=32,         # 解码器宽度基数
        num_upsamples=3,          # 上采样次数：对 stride=8 输入，3次×2可达原图尺度
        skip_c1_channels=256,     # 浅层 skip（c1）的通道数（ResNet50 layer1=256）
        use_residual=True,        # 是否与原图做残差融合
        **kwargs
    ):
        super().__init__()
        assert num_upsamples in (2, 3), "建议使用 2 或 3 个上采样块"

        self.num_upsamples = num_upsamples
        self.use_residual = use_residual

        # 1) 输入投影：把深层特征压到更窄的通道，降低解码成本
        self.proj = ConvBNReLU(in_channels, base_channels * 4, k=1, s=1)

        # 2) 上采样块
        # up1: stride/2，输出通道 base*2
        self.up1 = PSUpsample(base_channels * 4, base_channels * 2, scale=2)
        # 与 c1 融合前先把 c1 降维到 base*2
        self.skip_c1_proj = ConvBNReLU(skip_c1_channels, base_channels * 2, k=1, s=1)
        # 融合后再做一小步卷积整合
        self.fuse1 = ConvBNReLU(base_channels * 4, base_channels * 2, k=3, s=1)
        self.res1 = ResBlock(base_channels * 2)

        # up2: stride/2，再次上采样，输出通道 base
        self.up2 = PSUpsample(base_channels * 2, base_channels, scale=2)
        self.res2 = ResBlock(base_channels)

        # 可选第三次上采样，直接到 stride=1
        if self.num_upsamples == 3:
            self.up3 = PSUpsample(base_channels, base_channels // 2, scale=2)
            self.res3 = ResBlock(base_channels // 2)
            final_in_ch = base_channels // 2
        else:
            final_in_ch = base_channels

        # 3) 输出头
        self.out_conv = nn.Conv2d(final_in_ch, 3, kernel_size=3, stride=1, padding=1)

        # 可学习残差权重
        self.residual_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, shared_features, original_img=None, skip_features=None):
        """
        参数:
          shared_features: 深层特征 [B, C_in, Hs, Ws]，建议 p3 或 c2
          original_img: 原始图像 [B, 3, H, W]，用于尺寸对齐与残差融合
          skip_features: 字典，可传 {'c1': tensor}，其中 c1 尺度应为 stride=4
        返回:
          enhanced: [B, 3, H, W]，数值范围 [0, 1]
        """
        x = self.proj(shared_features)       # [B, 4B, Hs, Ws]

        # up1 + 跳跃连接（c1）
        x = self.up1(x)                      # [B, 2B, Hs*2, Ws*2]  (stride从8->4)
        if skip_features is not None and 'c1' in skip_features and skip_features['c1'] is not None:
            c1 = skip_features['c1']
            c1_r = self.skip_c1_proj(c1)     # [B, 2B, Hs*2, Ws*2]
            # 对齐空间尺寸（理论上应已一致；保险起见加一层对齐）
            if c1_r.shape[2:] != x.shape[2:]:
                c1_r = F.interpolate(c1_r, size=x.shape[2:], mode='bilinear', align_corners=False)
            x = torch.cat([x, c1_r], dim=1)  # [B, 4B, ...]
            x = self.fuse1(x)                # [B, 2B, ...]
        x = self.res1(x)

        # up2
        x = self.up2(x)                      # [B, B, ...] (stride从4->2)
        x = self.res2(x)

        # up3（可选）
        if self.num_upsamples == 3:
            x = self.up3(x)                  # [B, B//2, ...] (stride从2->1)
            x = self.res3(x)

        enhanced = self.out_conv(x)          # [B, 3, H', W']

        # 若提供原图，做尺寸对齐与残差融合
        if original_img is not None:
            if enhanced.shape[2:] != original_img.shape[2:]:
                enhanced = F.interpolate(enhanced, size=original_img.shape[2:], mode='bilinear', align_corners=False)
            if self.use_residual:
                enhanced = enhanced + self.residual_scale * original_img

        return torch.sigmoid(enhanced)


# 兼容封装：保持原 SimpleEnhancer 接口
class SimpleEnhancer(nn.Module):
    def __init__(self, in_channels=256, features=32, num_upsamples=3, **kwargs):
        super().__init__()
        self.enhancer = ImprovedEnhancer(
            in_channels=in_channels,
            base_channels=features,
            num_upsamples=num_upsamples,
            **kwargs
        )

    def forward(self, x):
        return self.enhancer(x, original_img=None, skip_features=None)


__all__ = ["ImprovedEnhancer", "SimpleEnhancer"]


# ======================= 损失：L1 + 感知损失 =======================

class VGGFeatureExtractor(nn.Module):
    """
    使用预训练 VGG19 提取感知特征（默认提取 relu1_2, relu2_2, relu3_4, relu4_4）
    输入假设在 [0,1]，内部自动按 ImageNet 均值/方差做归一化
    """
    def __init__(self, layers=('relu1_2', 'relu2_2', 'relu3_4', 'relu4_4')):
        super().__init__()
        assert tvm is not None, "torchvision 未安装，无法使用 VGG 感知损失"
        vgg = tvm.vgg19(weights=VGG19_Weights.DEFAULT).features.eval()
        for p in vgg.parameters():
            p.requires_grad = False
        self.vgg = vgg
        self.layers = layers
        # 预定义各激活层在 features 中的索引
        self.name_to_idx = {
            'relu1_2': 3,
            'relu2_2': 8,
            'relu3_4': 17,
            'relu4_4': 26,
            'relu5_4': 35
        }
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1))
        self.register_buffer('std',  torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1))

    @torch.no_grad()
    def _normalize(self, x):
        # x in [0,1]
        return (x - self.mean) / self.std

    def forward(self, x):
        x = self._normalize(x)
        feats = {}
        out = x
        max_idx = max(self.name_to_idx[l] for l in self.layers)
        for i, layer in enumerate(self.vgg):
            out = layer(out)
            for name, idx in self.name_to_idx.items():
                if i == idx and name in self.layers:
                    feats[name] = out
            if i >= max_idx and len(feats) == len(self.layers):
                break
        return feats


class L1PerceptualLoss(nn.Module):
    """
    组合损失：像素 L1 + 感知 L1
    weights: 各感知层的权重系数，长度与 layers 对齐
    """
    def __init__(
        self,
        layers=('relu1_2', 'relu2_2', 'relu3_4', 'relu4_4'),
        weights=(1.0, 0.5, 0.25, 0.125),
        l1_weight=1.0,
        perceptual_weight=1.0
    ):
        super().__init__()
        assert len(layers) == len(weights)
        self.feat_net = VGGFeatureExtractor(layers=layers)
        self.layers = layers
        self.weights = weights
        self.l1_weight = l1_weight
        self.perc_weight = perceptual_weight

    def forward(self, pred, target):
        # 像素域 L1
        loss_l1 = F.l1_loss(pred, target)

        # 感知域 L1
        with torch.no_grad():
            tgt_feats = self.feat_net(target)
        pred_feats = self.feat_net(pred)

        loss_perc = 0.0
        for name, w in zip(self.layers, self.weights):
            loss_perc = loss_perc + w * F.l1_loss(pred_feats[name], tgt_feats[name])

        return self.l1_weight * loss_l1 + self.perc_weight * loss_perc
