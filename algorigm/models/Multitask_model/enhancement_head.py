import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models import VGG16_Weights
from configs.enhancement_config import EnhancementConfig

class FeatureFusionAdapter(nn.Module):
    """
    特征融合适配器 - 高效优化版本
    在保持效果的前提下大幅减少参数和计算量
    """
    
    def __init__(self, fusion_method='concat', output_channels=256):
        super().__init__()
        self.fusion_method = fusion_method
        self.output_channels = output_channels
        
        print(f"创建高效特征融合适配器: 方法={fusion_method}, 输出通道={output_channels}")
        
        # 1. c4高效降维模块（关键优化：先大幅降维）
        self.c4_reduce = nn.Sequential(
            nn.Conv2d(2048, 256, kernel_size=1),  # 1x1卷积，8倍降维
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        
        # 2. 高效上采样模块（使用PixelShuffle）
        self.c4_upsample = nn.Sequential(
            # 第1次上采样：H/32 → H/16 (使用PixelShuffle)
            nn.Conv2d(256, 256 * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2),  # 将256*4通道重组为256通道，尺寸2倍
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            # 第2次上采样：H/16 → H/8
            nn.Conv2d(256, 256 * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            # 第3次上采样：H/8 → H/4
            nn.Conv2d(256, 256 * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        
        # 3. 特征融合模块（保持原接口）
        if fusion_method == 'concat':
            # 拼接融合：c1(256) + c4_up(256) = 512
            self.feature_fusion = nn.Sequential(
                nn.Conv2d(256 + 256, output_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(output_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(output_channels, output_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(output_channels),
                nn.ReLU(inplace=True),
            )
        elif fusion_method == 'add':
            # 加法融合：需要投影到相同维度
            self.c1_proj = nn.Conv2d(256, output_channels, kernel_size=1)
            self.c4_up_proj = nn.Conv2d(256, output_channels, kernel_size=1)
            self.feature_fusion = nn.Sequential(
                nn.Conv2d(output_channels, output_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(output_channels),
                nn.ReLU(inplace=True),
            )
        else:
            raise ValueError(f"不支持的融合方法: {fusion_method}")
        
        # 4. 可选：通道注意力模块（增强融合效果）
        self.use_attention = True
        if self.use_attention:
            self.channel_attention = ChannelAttention(512 if fusion_method == 'concat' else output_channels)
        
        # 初始化权重
        self._initialize_weights()
        
        # 计算并打印参数量
        total_params = sum(p.numel() for p in self.parameters())
        print(f"高效适配器参数总量: {total_params:,} (优化前: ~12,100,000)")
        print(f"参数量减少: {(12100000 - total_params) / 12100000 * 100:.1f}%")
    
    def _initialize_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, features_dict):
        """
        前向传播 - 接口完全兼容原版本
        
        Args:
            features_dict: 包含c1和c4特征的字典
                - c1: [B, 256, H/4, W/4] 浅层细节特征
                - c4: [B, 2048, H/32, W/32] 深层语义特征
                
        Returns:
            fused_features: [B, output_channels, H/4, W/4] 融合后的特征
        """
        c1 = features_dict['c1']
        c4 = features_dict['c4']
        
        # 1. c4特征降维
        c4_reduced = self.c4_reduce(c4)  # [B, 256, H/32, W/32]
        
        # 2. 高效上采样到c1的尺寸
        c4_up = self.c4_upsample(c4_reduced)  # [B, 256, H/4, W/4]
        
        # 3. 确保尺寸精确匹配（安全处理）
        if c1.shape[-2:] != c4_up.shape[-2:]:
            c4_up = F.interpolate(
                c4_up, 
                size=c1.shape[-2:], 
                mode='bilinear', 
                align_corners=False
            )
        
        # 4. 特征融合
        if self.fusion_method == 'concat':
            fused = torch.cat([c1, c4_up], dim=1)  # [B, 512, H/4, W/4]
            
            # 可选：应用通道注意力
            if self.use_attention:
                fused = self.channel_attention(fused)
                
            features = self.feature_fusion(fused)   # [B, output_channels, H/4, W/4]
        elif self.fusion_method == 'add':
            c1_proj = self.c1_proj(c1)
            c4_up_proj = self.c4_up_proj(c4_up)
            fused = c1_proj + c4_up_proj
            
            # 可选：应用通道注意力
            if self.use_attention and hasattr(self, 'channel_attention'):
                fused = self.channel_attention(fused)
                
            features = self.feature_fusion(fused)
        
        return features
    
    def get_state_dict(self):
        """获取适配器状态字典（保持接口兼容）"""
        return self.state_dict()
    
    def load_state_dict(self, state_dict, strict=True):
        """加载适配器状态字典（保持接口兼容）"""
        return super().load_state_dict(state_dict, strict)


class ChannelAttention(nn.Module):
    """
    通道注意力模块
    增强重要通道，抑制不重要通道
    """
    
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1, bias=False)
        )
        
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        scale = self.sigmoid(out)
        return x * scale


# 可选：深度可分离卷积版本（进一步轻量化）
class DepthwiseSeparableFeatureFusionAdapter(FeatureFusionAdapter):
    """
    深度可分离卷积版本 - 极致轻量化
    用于移动端或资源受限场景
    """
    
    def __init__(self, fusion_method='concat', output_channels=256):
        super().__init__(fusion_method, output_channels)
        
        # 覆盖特征融合模块为深度可分离版本
        if fusion_method == 'concat':
            self.feature_fusion = nn.Sequential(
                # 深度可分离卷积
                nn.Conv2d(512, 512, kernel_size=3, padding=1, groups=512),  # 深度卷积
                nn.Conv2d(512, output_channels, kernel_size=1),  # 逐点卷积
                nn.BatchNorm2d(output_channels),
                nn.ReLU(inplace=True),
                
                # 第二层
                nn.Conv2d(output_channels, output_channels, kernel_size=3, padding=1, groups=output_channels),
                nn.Conv2d(output_channels, output_channels, kernel_size=1),
                nn.BatchNorm2d(output_channels),
                nn.ReLU(inplace=True),
            )
        
        print("使用深度可分离卷积适配器（极致轻量化）")


# 接口兼容性包装器
def create_feature_fusion_adapter(fusion_method='concat', output_channels=256, efficient=True):
    """
    创建特征融合适配器的工厂函数
    保持与原有代码的完全兼容
    """
    if efficient:
        return FeatureFusionAdapter(fusion_method, output_channels)
    else:
        # 保持与原版本兼容的接口
        return FeatureFusionAdapter(fusion_method, output_channels)

# 修改 AdaptiveUNetEnhancementHead 类的 forward 方法
class AdaptiveUNetEnhancementHead(nn.Module):
    """真正的自适应U-Net增强头，修复尺寸匹配问题"""
    
    def __init__(self, input_channels=256, output_channels=3):
        super().__init__()
        
        print(f"初始化自适应U-Net增强头: 输入通道={input_channels}")
        
        # 编码器部分
        self.enc1 = nn.Sequential(
            nn.Conv2d(input_channels, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        
        self.pool1 = nn.MaxPool2d(2)
        
        self.enc2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        
        self.pool2 = nn.MaxPool2d(2)
        
        # 瓶颈层
        self.bottleneck = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )
        
        # 解码器部分
        self.upconv2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec2 = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1),  # 512 = 256(上采样) + 256(enc2输出)
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        
        self.upconv1 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1),  # 256 = 128(上采样) + 128(enc1输出)
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        
        # 输出层
        self.output = nn.Conv2d(128, output_channels, kernel_size=1)
        
        print(f"参数总量: {sum(p.numel() for p in self.parameters()):,}")
    
    def forward(self, x, target_size=None):
        """
        x: 输入特征 [B, C, H_in, W_in]
        target_size: 目标输出尺寸 (H_out, W_out)
        """
        # 保存原始输入尺寸
        original_size = x.shape[-2:]
        
        # 编码器路径
        enc1_out = self.enc1(x)  # [B, 128, H, W]
        
        # 检查是否需要下采样
        if enc1_out.shape[-1] >= 4:  # 确保尺寸足够大
            x_pool1 = self.pool1(enc1_out)  # [B, 128, H/2, W/2]
        else:
            x_pool1 = enc1_out  # 尺寸太小，跳过下采样
        
        enc2_out = self.enc2(x_pool1)  # [B, 256, H/2, W/2] 或 [B, 256, H, W]
        
        # 检查是否需要第二次下采样
        if enc2_out.shape[-1] >= 4:
            x_pool2 = self.pool2(enc2_out)  # [B, 256, H/4, W/4]
        else:
            x_pool2 = enc2_out  # 尺寸太小，跳过下采样
        
        # 瓶颈层
        x_bottleneck = self.bottleneck(x_pool2)  # [B, 512, H/4, W/4] 或 [B, 512, H/2, W/2]
        
        # 解码器路径 - 修复尺寸匹配问题
        try:
            # 第一次上采样
            x_up2 = self.upconv2(x_bottleneck)
            
            # 确保跳跃连接尺寸匹配
            if x_up2.shape[-2:] != enc2_out.shape[-2:]:
                # 自适应调整尺寸
                x_up2 = F.interpolate(
                    x_up2, 
                    size=enc2_out.shape[-2:], 
                    mode='bilinear', 
                    align_corners=False
                )
            
            # 跳跃连接
            x_cat2 = torch.cat([x_up2, enc2_out], dim=1)
            x_dec2 = self.dec2(x_cat2)  # [B, 256, H/2, W/2]
            
            # 第二次上采样
            x_up1 = self.upconv1(x_dec2)
            
            # 确保跳跃连接尺寸匹配
            if x_up1.shape[-2:] != enc1_out.shape[-2:]:
                x_up1 = F.interpolate(
                    x_up1,
                    size=enc1_out.shape[-2:],
                    mode='bilinear',
                    align_corners=False
                )
            
            # 跳跃连接
            x_cat1 = torch.cat([x_up1, enc1_out], dim=1)
            x_dec1 = self.dec1(x_cat1)  # [B, 128, H, W]
            
        except Exception as e:
            print(f"U-Net解码器错误: {e}")
            print(f"尺寸信息: x_bottleneck={x_bottleneck.shape}, enc2_out={enc2_out.shape}, enc1_out={enc1_out.shape}")
            # 回退到简单处理
            x_dec1 = F.interpolate(x_bottleneck, size=original_size, mode='bilinear')
            x_dec1 = self.output(x_dec1)
            return torch.sigmoid(x_dec1)
        
        # 输出层
        residual = self.output(x_dec1)
        
        # 调整到目标尺寸
        if target_size is not None:
            current_size = residual.shape[-2:]
            if current_size != target_size:
                residual = F.interpolate(
                    residual,
                    size=target_size,
                    mode='bilinear',
                    align_corners=False
                )
        
        # 输出
        enhanced = torch.sigmoid(residual)
        
        return enhanced

    def _adaptive_upsample(self, x, target_size):
        """可学习的自适应上采样 - 保持原有但简化"""
        # 简单插值+卷积精修
        x = F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)
        # 精修卷积
        conv = nn.Conv2d(x.shape[1], x.shape[1], kernel_size=3, padding=1).to(x.device)
        x = F.relu(conv(x))
        return x


class AdaptiveUpsampleBlock(nn.Module):
    """自适应上采样块 - U-Net核心组件"""
    
    def __init__(self, in_channels, out_channels, scale_factor=2):
        super().__init__()
        self.scale_factor = scale_factor
        
        # 上采样路径：PixelShuffle + 卷积精修
        self.upsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels * (scale_factor ** 2), kernel_size=3, padding=1),
            nn.PixelShuffle(scale_factor),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        
        # 特征精修
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x):
        x = self.upsample(x)
        x = self.refine(x)
        return x


class SimpleAdaptiveEnhancementHead(nn.Module):
    """简化但有效的增强头 - 用于快速验证"""
    
    def __init__(self, input_channels=256, output_channels=3):  # ✅ 改为256
        super().__init__()
        
        print("创建简化有效增强头...")
        
        # 根据实际输入通道调整
        self.initial_upsample = nn.Sequential(
            nn.Conv2d(input_channels, 128, kernel_size=1),  # 适应任意输入
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # 2倍上采样
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  # 再2倍
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        # 关键修改2：添加残差块（增强特征）
        self.residual_blocks = nn.Sequential(
            ResidualBlock(32, 32),
            ResidualBlock(32, 32),
            ResidualBlock(32, 32)
        )
        
        # 关键修改3：直接输出，简化流程
        self.output = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, output_channels, kernel_size=3, padding=1),
            nn.Sigmoid()
        )
        
        # 关键修改4：可学习的初始化
        self._initialize_weights()
        
        print(f"参数: {sum(p.numel() for p in self.parameters()):,}")
    
    def _initialize_weights(self):
        """确保输出不是全黑"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        
        # 特别初始化输出层，避免全黑
        if isinstance(self.output[-2], nn.Conv2d):
            nn.init.normal_(self.output[-2].weight, mean=0.0, std=0.02)
        nn.init.constant_(self.output[-2].bias, 0.5)
    
    def forward(self, x, target_size=None):
        """
        x: 输入特征 [B, C, H_in, W_in]
        target_size: 目标输出尺寸 (H_out, W_out) - 新增参数
        """
        # 1. 立即上采样到合理分辨率
        x = self.initial_upsample(x)  # [B, 32, H_in*4, W_in*4]
        
        # 2. 特征增强
        x = self.residual_blocks(x)
        
        # 3. 生成输出
        enhanced = self.output(x)
        
        # ============== 关键修改：自适应尺寸调整 ==============
        if target_size is not None:
            if enhanced.shape[-2:] != target_size:
                # 使用插值调整
                enhanced = F.interpolate(
                    enhanced, 
                    size=target_size, 
                    mode='bilinear', 
                    align_corners=False
                )
        # ===================================================
        
        return enhanced


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()
    
    def forward(self, x):
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += identity
        return self.relu(out)  # 标准残差块：相加后再ReLU


# 简化增强头适配（修改输入通道）
def create_adaptive_enhancement_head(input_channels=256, use_hr_bypass=False):
    """
    创建自适应增强头（保持接口兼容）
    
    Args:
        input_channels: 基础输入通道数
        use_hr_bypass: 是否使用高清旁路
    """
    
    # 如果使用高清旁路，增强头需要处理更多通道
    if use_hr_bypass:
        # 融合后的特征通道数
        final_channels = 256  # AdaptiveResolutionFusion输出256通道
    else:
        final_channels = input_channels
    
    # 保持原有接口，仅调整输入通道
    if EnhancementConfig.USE_SIMPLE_ENHANCEMENT_HEAD:
        return SimpleAdaptiveEnhancementHead(
            input_channels=final_channels,
            output_channels=3
        )
    else:
        return AdaptiveUNetEnhancementHead(
            input_channels=final_channels,
            output_channels=3
        )


# 在 enhancement_head.py 中修复 VGGPerceptualLoss 类：

class VGGPerceptualLoss(nn.Module):
    """基于VGG16的感知损失 - 增强版：包含更多浅层特征"""
    
    def __init__(self, vgg_layers=['relu1_2', 'relu2_2', 'relu3_3']):
        super().__init__()
        
        # 使用正确的方式加载预训练的VGG16模型
        vgg_model = torchvision.models.vgg16(weights=torchvision.models.VGG16_Weights.IMAGENET1K_V1).features
        
        # 创建层名到索引的映射
        self.layer_index_map = {  # 改为实例属性
            'relu1_1': 0, 'relu1_2': 2,
            'relu2_1': 5, 'relu2_2': 7,
            'relu3_1': 10, 'relu3_2': 12, 'relu3_3': 14,
            'relu4_1': 17, 'relu4_2': 19, 'relu4_3': 21,
            'relu5_1': 24, 'relu5_2': 26, 'relu5_3': 28
        }
        
        # 反向映射：索引到层名
        self.index_layer_map = {v: k for k, v in self.layer_index_map.items()}
        
        # 获取需要的层索引
        selected_indices = [self.layer_index_map[layer] for layer in vgg_layers if layer in self.layer_index_map]
        selected_indices = sorted(selected_indices)
        
        if not selected_indices:
            selected_indices = [2, 7, 14, 21]  # 增强版：包含更多层
        
        # 提取指定的层
        self.feature_extractor = nn.ModuleList()
        self.layer_names = []
        
        for idx in selected_indices:
            if idx < len(vgg_model):
                self.feature_extractor.append(vgg_model[:idx+1])
                layer_name = self._get_layer_name(idx)  # 这里调用方法
                self.layer_names.append(layer_name)
        
        # 冻结VGG参数
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
        
        # 设置模型为评估模式
        for module in self.feature_extractor:
            module.eval()
        
        # 注册VGG的归一化参数
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        
        # 损失函数
        self.l1_loss = nn.L1Loss()
        
        print(f"增强VGG16感知损失初始化，使用层: {self.layer_names}")
    
    def _get_layer_name(self, idx):
        """根据索引获取层名 - 修复版"""
        # 直接使用预定义的映射
        if hasattr(self, 'index_layer_map') and idx in self.index_layer_map:
            return self.index_layer_map[idx]
        
        # 后备方案
        layer_names = {
            0: 'relu1_1', 2: 'relu1_2',
            5: 'relu2_1', 7: 'relu2_2',
            10: 'relu3_1', 12: 'relu3_2', 14: 'relu3_3',
            17: 'relu4_1', 19: 'relu4_2', 21: 'relu4_3',
            24: 'relu5_1', 26: 'relu5_2', 28: 'relu5_3'
        }
        return layer_names.get(idx, f'layer_{idx}')
    
    def normalize(self, x):
        """VGG输入归一化"""
        return (x - self.mean) / self.std
    
    def forward(self, x, y):
        """计算感知损失"""
        # 确保输入在[0,1]范围内
        x = torch.clamp(x, 0, 1)
        y = torch.clamp(y, 0, 1)
        
        # 归一化输入
        x_norm = self.normalize(x)
        y_norm = self.normalize(y)
        
        loss = 0.0
        
        # 逐层提取特征并计算损失
        for i, layer in enumerate(self.feature_extractor):
            with torch.no_grad():  # VGG不计算梯度
                features_x = layer(x_norm)
                features_y = layer(y_norm)
            
            # 计算当前层的特征差异
            layer_loss = self.l1_loss(features_x, features_y)
            
            # 加权求和（深层特征权重更大）
            weight = 1.0 / (2 ** (len(self.feature_extractor) - i - 1))
            loss += weight * layer_loss
        
        return loss
    
# 简化版 VGGPerceptualLoss

class SimpleVGGPerceptualLoss(nn.Module):
    """简化的VGG感知损失，避免复杂映射"""
    
    def __init__(self, vgg_layers=['relu1_2', 'relu2_2', 'relu3_3']):  # ✅ 统一默认层
        super().__init__()
        
        # 加载预训练的VGG16模型
        vgg_model = torchvision.models.vgg16(weights=torchvision.models.VGG16_Weights.IMAGENET1K_V1).features
        
        # 预先定义常用的层
        layer_indices = {
            'relu1_2': 2,
            'relu2_2': 7,
            'relu3_3': 14,
            'relu4_3': 21
        }
        
        # 选择要提取的层索引
        self.selected_indices = []
        for layer_name in vgg_layers:
            if layer_name in layer_indices:
                self.selected_indices.append(layer_indices[layer_name])
        
        # 如果没有指定有效的层，使用默认
        if not self.selected_indices:
            self.selected_indices = [7, 14]  # relu2_2, relu3_3
        
        # 提取特征层
        self.feature_layers = nn.ModuleList()
        self.layer_names = []
        
        for idx in self.selected_indices:
            if idx < len(vgg_model):
                self.feature_layers.append(vgg_model[:idx+1])
                self.layer_names.append(f'layer_{idx}')
        
        # 冻结参数
        for param in self.feature_layers.parameters():
            param.requires_grad = False
        
        # 设置评估模式
        for module in self.feature_layers:
            module.eval()
        
        # 归一化参数
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        
        # 损失函数
        self.l1_loss = nn.L1Loss()
        
        print(f"简化VGG感知损失初始化，使用层索引: {self.selected_indices}")
    
    def normalize(self, x):
        """VGG输入归一化"""
        return (x - self.mean) / self.std
    
    def forward(self, x, y):
        """计算感知损失"""
        x = torch.clamp(x, 0, 1)
        y = torch.clamp(y, 0, 1)
        
        x_norm = self.normalize(x)
        y_norm = self.normalize(y)
        
        loss = 0.0
        
        for i, layer in enumerate(self.feature_layers):
            with torch.no_grad():
                features_x = layer(x_norm)
                features_y = layer(y_norm)
            
            layer_loss = self.l1_loss(features_x, features_y)
            weight = 1.0 / (2 ** (len(self.feature_layers) - i - 1))
            loss += weight * layer_loss
        
        return loss


class GradientLoss(nn.Module):
    """
    梯度损失：确保输出图像保留清晰的边缘
    计算图像在x和y方向上的梯度差异
    """
    
    def __init__(self, loss_type='l1'):
        super().__init__()
        self.loss_type = loss_type
        
        # 定义Sobel算子（用于梯度计算）
        self.sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        
        if loss_type == 'l1':
            self.criterion = nn.L1Loss()
        elif loss_type == 'l2':
            self.criterion = nn.MSELoss()
        else:
            raise ValueError(f"Unsupported loss type: {loss_type}")
    
    def compute_gradients(self, img):
        """计算图像的梯度图"""
        if img.shape[1] == 3:  # RGB图像
            # 分别计算每个通道的梯度，然后取平均
            gradients_x = []
            gradients_y = []
            
            for i in range(3):
                channel = img[:, i:i+1, :, :]
                
                # 应用Sobel滤波器
                grad_x = F.conv2d(channel, self.sobel_x.to(img.device), padding=1)
                grad_y = F.conv2d(channel, self.sobel_y.to(img.device), padding=1)
                
                gradients_x.append(grad_x)
                gradients_y.append(grad_y)
            
            grad_x = torch.mean(torch.stack(gradients_x, dim=1), dim=1, keepdim=True)
            grad_y = torch.mean(torch.stack(gradients_y, dim=1), dim=1, keepdim=True)
        else:  # 单通道特征图
            grad_x = F.conv2d(img, self.sobel_x.to(img.device), padding=1)
            grad_y = F.conv2d(img, self.sobel_y.to(img.device), padding=1)
        
        return grad_x, grad_y
    
    def forward(self, enhanced, reference):
        """计算梯度损失"""
        # 确保输入在[0,1]范围内
        enhanced = torch.clamp(enhanced, 0, 1)
        reference = torch.clamp(reference, 0, 1)
        
        # 计算梯度
        enhanced_grad_x, enhanced_grad_y = self.compute_gradients(enhanced)
        ref_grad_x, ref_grad_y = self.compute_gradients(reference)
        
        # 计算梯度损失
        loss_x = self.criterion(enhanced_grad_x, ref_grad_x)
        loss_y = self.criterion(enhanced_grad_y, ref_grad_y)
        
        # 总梯度损失
        total_loss = (loss_x + loss_y) / 2.0
        
        return total_loss


class EnhancedEnhancementLoss(nn.Module):
    """
    增强的增强损失函数
    包含像素损失、感知损失和梯度损失
    """
    
    def __init__(self, use_perceptual_loss=True, use_gradient_loss=True,
                 perceptual_weight=1.0, gradient_weight=0.5,
                 vgg_layers=None, device=None):
        super().__init__()
        
        # 基础像素损失
        self.pixel_loss = nn.L1Loss()
        self.use_perceptual_loss = use_perceptual_loss
        self.use_gradient_loss = use_gradient_loss
        self.perceptual_weight = perceptual_weight
        self.gradient_weight = gradient_weight
        
        # 感知损失 - 使用简化版确保稳定
        if use_perceptual_loss:
            if vgg_layers is None:
                vgg_layers = ['relu2_2', 'relu3_3']
            
            try:
                # 尝试使用原版
                self.perceptual_loss = VGGPerceptualLoss(vgg_layers)
            except (AttributeError, TypeError) as e:
                print(f"⚠️ VGGPerceptualLoss初始化失败: {e}")
                print("使用简化版VGG感知损失")
                # 创建简化版实例
                self.perceptual_loss = SimpleVGGPerceptualLoss(vgg_layers)
            
            if device is not None:
                self.perceptual_loss.to(device)
            
            print(f"使用VGG感知损失，权重: {perceptual_weight}，使用层: {vgg_layers}")
        
        # 梯度损失
        if use_gradient_loss:
            self.gradient_loss = GradientLoss(loss_type='l1')
            print(f"使用梯度损失，权重: {gradient_weight}")
    
    def forward(self, enhanced_images, reference_images):
        """计算增强损失"""
        # 确保尺寸一致
        if enhanced_images.shape[-2:] != reference_images.shape[-2:]:
            enhanced_images = F.interpolate(
                enhanced_images, 
                size=reference_images.shape[-2:], 
                mode='bilinear', 
                align_corners=False
            )
        
        # 基础像素损失
        pixel_loss = self.pixel_loss(enhanced_images, reference_images)
        
        total_loss = pixel_loss
        perceptual_loss_value = torch.tensor(0.0).to(enhanced_images.device)
        gradient_loss_value = torch.tensor(0.0).to(enhanced_images.device)
        
        # 添加感知损失
        if self.use_perceptual_loss and hasattr(self, 'perceptual_loss'):
            try:
                perceptual_loss_value = self.perceptual_loss(enhanced_images, reference_images)
                total_loss = total_loss + self.perceptual_weight * perceptual_loss_value
            except Exception as e:
                print(f"⚠️ 感知损失计算失败: {e}")
                perceptual_loss_value = torch.tensor(0.0).to(enhanced_images.device)
        
        # 添加梯度损失
        if self.use_gradient_loss and hasattr(self, 'gradient_loss'):
            try:
                gradient_loss_value = self.gradient_loss(enhanced_images, reference_images)
                total_loss = total_loss + self.gradient_weight * gradient_loss_value
            except Exception as e:
                print(f"⚠️ 梯度损失计算失败: {e}")
                gradient_loss_value = torch.tensor(0.0).to(enhanced_images.device)
        
        loss_dict = {
            'pixel_loss': pixel_loss,
            'perceptual_loss': perceptual_loss_value,
            'gradient_loss': gradient_loss_value,
            'total_loss': total_loss
        }
        
        return total_loss, loss_dict
    
class HighResolutionBypass(nn.Module):
    """
    高分辨率旁路模块 - 轻量化设计
    提取并保持高分辨率细节特征
    """
    
    def __init__(self, output_channels=32, resolution="H/2"):
        """
        Args:
            output_channels: 输出通道数（轻量化）
            resolution: 保持的分辨率，"H"（原始）或 "H/2"（半分辨率）
        """
        super().__init__()
        self.resolution = resolution
        self.output_channels = output_channels
        
        print(f"创建高分辨率旁路: 输出通道={output_channels}, 分辨率={resolution}")
        
        # 轻量化设计：减少层数和通道数
        if resolution == "H":
            # 保持原始分辨率 - 使用空洞卷积避免下采样
            self.feature_extractor = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, padding=2, dilation=2, stride=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, output_channels, kernel_size=3, padding=1, stride=1),
                nn.ReLU(inplace=True),
            )
            print("旁路模式：保持原始分辨率（空洞卷积）")
        else:  # "H/2"
            # 适度下采样到H/2 - 平衡细节保留和计算效率
            self.feature_extractor = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, padding=1, stride=2),  # H/2
                nn.ReLU(inplace=True),
                nn.Conv2d(16, output_channels, kernel_size=3, padding=1, stride=1),
                nn.ReLU(inplace=True),
            )
            print("旁路模式：半分辨率（H/2, W/2）")
        
        # 参数量统计
        total_params = sum(p.numel() for p in self.parameters())
        print(f"高清旁路参数量: {total_params:,} (极轻量)")
    
    def forward(self, x):
        """
        输入: [B, 3, H, W]
        输出: [B, C, H'] 其中 H' = H 或 H/2
        """
        features = self.feature_extractor(x)
        return features
    
    def get_output_resolution(self, input_size):
        """计算输出分辨率"""
        h, w = input_size
        if self.resolution == "H":
            return (h, w)
        else:  # "H/2"
            return (h // 2, w // 2)


class AdaptiveResolutionFusion(nn.Module):
    """
    自适应分辨率融合模块
    将高分辨率旁路特征与ResNet特征智能融合
    """
    
    def __init__(self, semantic_channels=256, hr_channels=32):
        super().__init__()
        
        print(f"创建自适应分辨率融合: 语义通道={semantic_channels}, HR通道={hr_channels}")
        
        # 语义特征上采样模块
        self.semantic_upsample = nn.Sequential(
            nn.Conv2d(semantic_channels, semantic_channels // 2, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
        )
        
        # HR特征处理模块
        self.hr_process = nn.Sequential(
            nn.Conv2d(hr_channels, hr_channels * 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        
        # 特征融合模块
        total_channels = (semantic_channels // 2) + (hr_channels * 2)
        self.fusion = nn.Sequential(
            nn.Conv2d(total_channels, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        
        # 参数量统计
        total_params = sum(p.numel() for p in self.parameters())
        print(f"融合模块参数量: {total_params:,}")
    
    def forward(self, semantic_features, hr_features):
        """
        输入:
          semantic_features: [B, 256, H/4, W/4] ResNet特征
          hr_features: [B, C, H'] 高分辨率特征
        
        输出: [B, 256, H'] 融合后的高分辨率特征
        """
        # 上采样语义特征到HR特征的分辨率
        semantic_up = self.semantic_upsample(semantic_features)
        
        # 确保尺寸匹配
        if semantic_up.shape[-2:] != hr_features.shape[-2:]:
            semantic_up = F.interpolate(
                semantic_up,
                size=hr_features.shape[-2:],
                mode='bilinear',
                align_corners=False
            )
        
        # 处理HR特征
        hr_processed = self.hr_process(hr_features)
        
        # 融合特征
        combined = torch.cat([semantic_up, hr_processed], dim=1)
        fused = self.fusion(combined)
        
        return fused
    
