import torch
import torch.nn as nn
import torchvision
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from configs.detection_config import Config
from algorigm.models.Multitask_model.enhancement_head import (
    AdaptiveUNetEnhancementHead, 
    SimpleAdaptiveEnhancementHead,
    FeatureFusionAdapter,
    DepthwiseSeparableFeatureFusionAdapter,
    EnhancedEnhancementLoss,  # 关键：替换为与独立模型相同的损失函数
    HighResolutionBypass,      # 新增：高清旁路
    AdaptiveResolutionFusion   # 新增：分辨率融合
)
from algorigm.utils.enhancement_utils import ImageEnhancer
import torch.nn.functional as F
import os


class MultiTaskFasterRCNN(nn.Module):
    """
    使用Hook方法的多任务Faster R-CNN模型 - 增强版：支持高清旁路
    """
    
    def __init__(self, num_classes=None, use_simple_enhancement=None):
        """
        初始化多任务模型
        
        Args:
            num_classes: 检测类别数
            use_simple_enhancement: 是否使用简易增强头，None则使用Config配置
        """
        super().__init__()
        
        # 使用提供的类别数或配置中的默认值
        if num_classes is None:
            num_classes = Config.NUM_CLASSES
        
        # 是否使用简易增强头
        if use_simple_enhancement is None:
            use_simple_enhancement = Config.USE_SIMPLE_ENHANCEMENT_HEAD
        
        print("=" * 60)
        print("创建多任务Faster R-CNN（支持高清旁路）:")
        print("=" * 60)
        print(f"  检测类别数: {num_classes}")
        print(f"  增强算法: {Config.ENHANCEMENT_METHOD}")
        print(f"  使用简易增强头: {use_simple_enhancement}")
        
        # 1. 创建完整的Faster R-CNN模型
        self.detector = torchvision.models.detection.fasterrcnn_resnet50_fpn(
            weights='DEFAULT' if not Config.DEVICE.type == 'cpu' else None,
            min_size=Config.MIN_SIZE,
            max_size=Config.MAX_SIZE
        )
        
        # 替换分类头以适应我们的类别数
        in_features = self.detector.roi_heads.box_predictor.cls_score.in_features
        self.detector.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        
        # 2. 提取ResNet50部分
        self._extract_resnet_backbone()
        
        # 3. 高清旁路模块（新增）
        self.use_hr_bypass = Config.USE_HR_BYPASS
        if self.use_hr_bypass:
            hr_config = Config.get_hr_bypass_config()
            self.hr_bypass = HighResolutionBypass(
                output_channels=hr_config['channels'],
                resolution=hr_config['resolution']
            )
            self.resolution_fusion = AdaptiveResolutionFusion(
                semantic_channels=256,
                hr_channels=hr_config['channels']
            )
            print("✅ 高分辨率旁路已启用")
        else:
            print("❌ 高分辨率旁路未启用")
        
        # 4. 统一适配器
        if Config.USE_LIGHT_ADAPTER:
            print("使用轻量级适配器")
            self.feature_adapter = DepthwiseSeparableFeatureFusionAdapter(
                fusion_method='concat',
                output_channels=256
            )
        else:
            print("使用标准适配器")
            self.feature_adapter = FeatureFusionAdapter(
                fusion_method='concat',
                output_channels=256
            )
        
        # 5. 增强头（根据是否使用高清旁路调整输入通道）
        enhancement_input_channels = 256  # 融合后固定256通道
        
        if use_simple_enhancement:
            print("使用简化增强头")
            self.enhancement_head = SimpleAdaptiveEnhancementHead(
                input_channels=enhancement_input_channels
            )
        else:
            print("使用自适应U-Net增强头")
            self.enhancement_head = AdaptiveUNetEnhancementHead(
                input_channels=enhancement_input_channels
            )
        
        # 6. 损失函数（使用与独立模型相同的EnhancedEnhancementLoss）
        print("\n损失配置:")
        print(f"  使用感知损失: {Config.USE_PERCEPTUAL_LOSS}")
        print(f"  使用梯度损失: {Config.USE_GRADIENT_LOSS}")
        
        perceptual_weight = Config.PERCEPTUAL_LOSS_WEIGHT
        gradient_weight = Config.GRADIENT_LOSS_WEIGHT
        
        if Config.USE_PERCEPTUAL_LOSS or Config.USE_GRADIENT_LOSS:
            print("使用增强损失函数")
            try:
                self.enhancement_loss = EnhancedEnhancementLoss(
                    use_perceptual_loss=Config.USE_PERCEPTUAL_LOSS,
                    use_gradient_loss=Config.USE_GRADIENT_LOSS,
                    perceptual_weight=perceptual_weight,
                    gradient_weight=gradient_weight,
                    vgg_layers=Config.PERCEPTUAL_LOSS_LAYERS,
                    device=Config.DEVICE
                )
            except Exception as e:
                print(f"警告: 无法加载增强损失: {e}")
                print("将仅使用L1像素损失")
                self.pixel_loss = nn.L1Loss()
                self.enhancement_loss = None
        else:
            print("仅使用L1像素损失")
            self.pixel_loss = nn.L1Loss()
            self.enhancement_loss = None
        
        # 7. 增强算法配置
        self.enhancement_method = Config.ENHANCEMENT_METHOD
        
        # 8. Hook相关变量
        self._features = {}  # 存储hook捕获的ResNet特征
        self._hook_handles = []  # hook句柄列表
        self._hr_features = None  # 存储高清旁路特征
            
        # 9. 训练控制
        self.freeze_enhancement = False
        self.return_enhanced = False
        
        # 10. 注册hook到ResNet层
        self._register_resnet_hooks()
        
        print("✅ 多任务模型初始化完成")
        print("=" * 60)

    def load_pretrained_enhancement_head(self, weights_path):
        """
        加载预训练的增强模块权重 - 增强版（支持高清旁路和适配器）
        """
        if not os.path.exists(weights_path):
            print(f"❌ 预训练权重文件不存在: {weights_path}")
            return False
        
        try:
            device = next(self.detector.parameters()).device
            checkpoint = torch.load(weights_path, map_location=device)
            
            print(f"\n=== 加载预训练增强模块权重 ===")
            print(f"权重文件: {weights_path}")
            
            # 初始化加载状态
            load_summary = {
                'adapter': False,
                'enhancement_head': False,
                'hr_bypass': False,
                'resolution_fusion': False
            }
            
            # 1. 加载适配器权重（关键：适配器在增强头和ResNet特征之间）
            if 'adapter_state_dict' in checkpoint:
                adapter_state_dict = checkpoint['adapter_state_dict']
                if hasattr(self, 'feature_adapter'):
                    # 处理可能的键名不匹配
                    new_adapter_state_dict = {}
                    for k, v in adapter_state_dict.items():
                        # 移除可能的冗余前缀
                        if k.startswith('feature_adapter.'):
                            new_k = k.replace('feature_adapter.', '')
                        else:
                            new_k = k
                        new_adapter_state_dict[new_k] = v
                    
                    missing_keys, unexpected_keys = self.feature_adapter.load_state_dict(
                        new_adapter_state_dict, 
                        strict=False
                    )
                    load_summary['adapter'] = True
                    print(f"✅ 加载适配器权重: {len(new_adapter_state_dict)}个参数")
                    if missing_keys:
                        print(f"  缺失键: {len(missing_keys)}个")
                    if unexpected_keys:
                        print(f"  额外键: {len(unexpected_keys)}个")
            
            # 2. 加载高清旁路权重（如果启用且权重存在）
            if self.use_hr_bypass:
                if 'hr_bypass' in checkpoint:
                    self.hr_bypass.load_state_dict(checkpoint['hr_bypass'])
                    load_summary['hr_bypass'] = True
                    print("✅ 加载高清旁路权重")
                
                if 'resolution_fusion' in checkpoint:
                    self.resolution_fusion.load_state_dict(checkpoint['resolution_fusion'])
                    load_summary['resolution_fusion'] = True
                    print("✅ 加载分辨率融合权重")
            
            # 3. 加载增强头权重
            if 'enhancement_head_state_dict' in checkpoint:
                enhancement_state_dict = checkpoint['enhancement_head_state_dict']
                
                # 处理可能的键名不匹配
                new_enhancement_state_dict = {}
                for k, v in enhancement_state_dict.items():
                    # 移除可能的冗余前缀
                    if k.startswith('enhancement_head.'):
                        new_k = k.replace('enhancement_head.', '')
                    else:
                        new_k = k
                    new_enhancement_state_dict[new_k] = v
                
                missing_keys, unexpected_keys = self.enhancement_head.load_state_dict(
                    new_enhancement_state_dict, 
                    strict=False
                )
                load_summary['enhancement_head'] = True
                print(f"✅ 加载增强头权重: {len(new_enhancement_state_dict)}个参数")
                
                if len(missing_keys) > 0:
                    print(f"  缺失键: {missing_keys[:3]}{'...' if len(missing_keys) > 3 else ''}")
                if len(unexpected_keys) > 0:
                    print(f"  额外键: {unexpected_keys[:3]}{'...' if len(unexpected_keys) > 3 else ''}")
            
            # 4. 从完整模型状态字典中提取（兼容性处理）
            elif 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
                
                # 提取增强头权重
                enhancement_keys = [k for k in state_dict.keys() if 'enhancement_head' in k]
                if enhancement_keys and hasattr(self, 'enhancement_head'):
                    enhancement_state_dict = {}
                    for key in enhancement_keys:
                        # 移除前缀，如'model.enhancement_head.' 或 'enhancement_head.'
                        new_key = key.replace('model.enhancement_head.', '').replace('enhancement_head.', '')
                        enhancement_state_dict[new_key] = state_dict[key]
                    
                    self.enhancement_head.load_state_dict(enhancement_state_dict, strict=False)
                    load_summary['enhancement_head'] = True
                    print(f"✅ 从完整模型提取增强头权重: {len(enhancement_keys)}个参数")
                
                # 提取适配器权重
                adapter_keys = [k for k in state_dict.keys() if 'adapter' in k]
                if adapter_keys and hasattr(self, 'feature_adapter'):
                    adapter_state_dict = {}
                    for key in adapter_keys:
                        new_key = key.replace('model.feature_adapter.', '').replace('feature_adapter.', '')
                        adapter_state_dict[new_key] = state_dict[key]
                    
                    self.feature_adapter.load_state_dict(adapter_state_dict, strict=False)
                    load_summary['adapter'] = True
                    print(f"✅ 从完整模型提取适配器权重: {len(adapter_keys)}个参数")
            
            # 5. 加载总结
            print(f"\n📊 权重加载总结:")
            total_loaded = sum(load_summary.values())
            total_modules = len(load_summary)
            for module, loaded in load_summary.items():
                status = "✅" if loaded else "❌"
                print(f"  {module}: {status}")
            
            print(f"总体成功率: {total_loaded}/{total_modules}")
            
            return total_loaded > 0  # 只要有任意模块加载成功就返回True
            
        except Exception as e:
            print(f"❌ 加载权重失败: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _extract_resnet_backbone(self):
        """
        从Faster R-CNN中提取ResNet50部分
        """
        # 保存原始的backbone（包含ResNet和FPN）
        self.full_backbone = self.detector.backbone
        
        # 提取ResNet部分
        if hasattr(self.detector.backbone, 'body'):
            # 新版本：backbone.body是ResNet
            self.resnet_backbone = self.detector.backbone.body
        elif hasattr(self.detector.backbone, 'backbone'):
            # 旧版本：backbone.backbone是ResNet
            self.resnet_backbone = self.detector.backbone.backbone
        else:
            # 直接尝试访问backbone本身
            self.resnet_backbone = self.detector.backbone
        
        print("已提取ResNet50 backbone用于增强任务")
    
    def _register_resnet_hooks(self):
        """
        注册hook到ResNet的关键层（c1和c4）
        """
        # 先移除所有已有的hook
        self._remove_hooks()
        
        # 重置特征存储
        self._features = {}
        
        # 定义hook函数
        def create_layer_hook(feature_name):
            def hook(module, input, output):
                self._features[feature_name] = output
                return output
            return hook
        
        # 注册hook到关键层
        layers_to_hook = {
            'layer1': 'c1',  # 浅层细节特征
            'layer4': 'c4'   # 深层语义特征
        }
        
        for layer_name, feature_name in layers_to_hook.items():
            if hasattr(self.resnet_backbone, layer_name):
                target_layer = getattr(self.resnet_backbone, layer_name)
                hook_handle = target_layer.register_forward_hook(
                    create_layer_hook(feature_name)
                )
                self._hook_handles.append(hook_handle)
                print(f"已注册hook到ResNet.{layer_name} (捕获{feature_name}特征)")
            else:
                print(f"警告: 未找到ResNet层: {layer_name}")
        
        print(f"总计注册了 {len(self._hook_handles)} 个hook")

    def clear_features(self):
        """清空保存的特征"""
        self._features.clear()
        self._hr_features = None

    def _remove_hooks(self):
        """移除所有hook"""
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles = []
    
    def forward(self, images, targets=None, enhancement_targets=None):
        """
        前向传播 - 增强版：支持高清旁路
        """
        # 清空前一次的特征
        self.clear_features()
        
        # 获取输入图像尺寸
        if images and len(images) > 0:
            input_size = images[0].shape[-2:]  # (H, W)
            
            # 提取高清旁路特征（如果启用）
            if self.use_hr_bypass:
                hr_features = []
                for img in images:
                    # 确保图像在[0,1]范围内
                    img_normalized = torch.clamp(img, 0, 1)
                    hr_feat = self.hr_bypass(img_normalized.unsqueeze(0))
                    hr_features.append(hr_feat.squeeze(0))
                self._hr_features = torch.stack(hr_features, dim=0) if hr_features else None
        else:
            input_size = None
        
        if targets is not None:
            # ========== 训练模式 ==========
            
            # 1. 计算检测损失（这会触发hook并捕获ResNet特征）
            detection_losses = self.detector(images, targets)
            
            # 关键修复：确保 total_detection_loss 是标量
            if isinstance(detection_losses, dict):
                # torchvision的Faster R-CNN返回字典
                total_detection_loss = 0.0
                for key, value in detection_losses.items():
                    if torch.is_tensor(value):
                        total_detection_loss += value
                    else:
                        total_detection_loss += float(value)
            elif torch.is_tensor(detection_losses):
                total_detection_loss = detection_losses
            else:
                total_detection_loss = torch.tensor(0.0, device=images[0].device)
            
            # 转换为张量
            if not torch.is_tensor(total_detection_loss):
                total_detection_loss = torch.tensor(total_detection_loss, device=images[0].device)
            
            # 2. 计算增强损失
            enhancement_loss_value = torch.tensor(0.0, device=images[0].device)
            enhancement_pixel_loss = torch.tensor(0.0, device=images[0].device)
            enhancement_perceptual_loss = torch.tensor(0.0, device=images[0].device)
            enhancement_gradient_loss = torch.tensor(0.0, device=images[0].device)
            enhanced_images = None
            
            # 关键：检查是否捕获到了ResNet特征且增强头未冻结
            if not self.freeze_enhancement and self._features and len(self._features) > 0:
                
                # 使用适配器融合ResNet特征
                semantic_features = self._fuse_resnet_features(self._features)
                
                # 关键改进：如果有高清旁路，进行特征融合
                if self.use_hr_bypass and self._hr_features is not None:
                    # 调整语义特征分辨率以匹配高清特征
                    if semantic_features.shape[-2:] != self._hr_features.shape[-2:]:
                        semantic_features = F.interpolate(
                            semantic_features,
                            size=self._hr_features.shape[-2:],
                            mode='bilinear',
                            align_corners=False
                        )
                    
                    # 特征融合
                    fused_features = self.resolution_fusion(semantic_features, self._hr_features)
                else:
                    fused_features = semantic_features
                
                # 生成增强图像，传递输入尺寸
                if fused_features is not None:
                    enhanced_images = self.enhancement_head(
                        fused_features, 
                        target_size=input_size
                    )
                
                # 计算增强损失
                if enhanced_images is not None and enhancement_targets is not None:
                    # 确保增强目标与增强头输出尺寸一致
                    enhancement_targets_resized = []
                    for target in enhancement_targets:
                        if target.shape[-2:] != input_size:
                            target_resized = F.interpolate(
                                target.unsqueeze(0),
                                size=input_size,
                                mode='bilinear',
                                align_corners=False
                            ).squeeze(0)
                            enhancement_targets_resized.append(target_resized)
                        else:
                            enhancement_targets_resized.append(target)
                    
                    if len(enhancement_targets_resized) > 0:
                        enhancement_targets_batch = torch.stack(enhancement_targets_resized)
                        
                        # 使用与独立模型相同的损失计算方式
                        if hasattr(self, 'enhancement_loss') and self.enhancement_loss is not None:
                            # EnhancedEnhancementLoss返回(total_loss, loss_dict)
                            total_enhancement_loss, loss_dict = self.enhancement_loss(
                                enhanced_images, 
                                enhancement_targets_batch
                            )
                            enhancement_loss_value = total_enhancement_loss
                            enhancement_pixel_loss = loss_dict.get('pixel_loss', enhancement_loss_value)
                            enhancement_perceptual_loss = loss_dict.get('perceptual_loss', torch.tensor(0.0))
                            enhancement_gradient_loss = loss_dict.get('gradient_loss', torch.tensor(0.0))
                        else:
                            # 回退到L1像素损失
                            enhancement_pixel_loss = self.pixel_loss(enhanced_images, enhancement_targets_batch)
                            enhancement_loss_value = enhancement_pixel_loss
            
            # 3. 计算联合损失
            detection_weight = getattr(Config, 'DETECTION_LOSS_WEIGHT', 1.0)
            enhancement_weight = getattr(Config, 'ENHANCEMENT_LOSS_WEIGHT', 0.1)
            
            total_loss = detection_weight * total_detection_loss + enhancement_weight * enhancement_loss_value
            
            # 4. 准备返回的损失字典
            result_dict = {
                'total_loss': total_loss,
                'detection_loss': total_detection_loss,
                'enhancement_loss': enhancement_loss_value,
                'pixel_loss': enhancement_pixel_loss,
                'perceptual_loss': enhancement_perceptual_loss,
                'gradient_loss': enhancement_gradient_loss,
            }
            
            # 添加检测损失的详细信息
            if isinstance(detection_losses, dict):
                result_dict['loss_classifier'] = detection_losses.get('loss_classifier', torch.tensor(0.0))
                result_dict['loss_box_reg'] = detection_losses.get('loss_box_reg', torch.tensor(0.0))
                result_dict['loss_objectness'] = detection_losses.get('loss_objectness', torch.tensor(0.0))
                result_dict['loss_rpn_box_reg'] = detection_losses.get('loss_rpn_box_reg', torch.tensor(0.0))
            else:
                result_dict['loss_classifier'] = torch.tensor(0.0, device=images[0].device)
                result_dict['loss_box_reg'] = torch.tensor(0.0, device=images[0].device)
                result_dict['loss_objectness'] = torch.tensor(0.0, device=images[0].device)
                result_dict['loss_rpn_box_reg'] = torch.tensor(0.0, device=images[0].device)
            
            return result_dict
            
        else:
            # ========== 评估/推理模式 ==========
            
            # 1. 获取检测结果（这会触发hook并捕获ResNet特征）
            detections = self.detector(images)
            
            # 2. 如果需要，生成增强图像
            if self.return_enhanced and not self.freeze_enhancement and self._features and len(self._features) > 0:
                # 融合ResNet特征
                semantic_features = self._fuse_resnet_features(self._features)
                
                # 处理高清旁路融合
                if self.use_hr_bypass and self._hr_features is not None:
                    if semantic_features.shape[-2:] != self._hr_features.shape[-2:]:
                        semantic_features = F.interpolate(
                            semantic_features,
                            size=self._hr_features.shape[-2:],
                            mode='bilinear',
                            align_corners=False
                        )
                    
                    fused_features = self.resolution_fusion(semantic_features, self._hr_features)
                else:
                    fused_features = semantic_features
                
                if fused_features is not None:
                    # 传递输入尺寸给增强头
                    enhanced_images = self.enhancement_head(
                        fused_features,
                        target_size=input_size
                    )
                    return detections, enhanced_images
                else:
                    return detections
            else:
                return detections
    
    def _fuse_resnet_features(self, features_dict):
        """使用适配器融合ResNet特征"""
        return self.feature_adapter(features_dict)
    
    def generate_enhancement_targets(self, images):
        """
        生成增强目标（用于训练）
        """
        if len(images) == 0:
            return []
        
        # 获取设备信息
        device = images[0].device
        
        # 调用增强工具，指定设备
        enhanced_images = ImageEnhancer.batch_enhance(
            images, 
            self.enhancement_method,
            device=device
        )
        
        return enhanced_images
    
    def train(self, mode=True):
        """设置训练模式"""
        super().train(mode)
        
        # 如果冻结增强头，将其设置为eval模式
        if self.freeze_enhancement and hasattr(self, 'enhancement_head'):
            self.enhancement_head.eval()
            # 冻结增强头的参数
            for param in self.enhancement_head.parameters():
                param.requires_grad = False
        
        return self
    
    def set_freeze_enhancement(self, freeze=True):
        """设置是否冻结增强头"""
        self.freeze_enhancement = freeze
        
        # 更新增强头的模式和梯度要求
        if hasattr(self, 'enhancement_head'):
            if freeze:
                self.enhancement_head.eval()
                for param in self.enhancement_head.parameters():
                    param.requires_grad = False
            else:
                self.enhancement_head.train()
                for param in self.enhancement_head.parameters():
                    param.requires_grad = True
        
        print(f"增强头冻结状态: {freeze}")
    
    def set_return_enhanced(self, return_enhanced=True):
        """设置是否返回增强图像"""
        self.return_enhanced = return_enhanced
    
    def get_parameter_groups(self):
        """获取参数分组（用于差异化学习率）"""
        # 检测相关参数
        detector_params = []
        for name, param in self.detector.named_parameters():
            if param.requires_grad:
                detector_params.append(param)
        
        # 增强相关参数（适配器 + 增强头 + 高清旁路）
        enhancement_params = []
        if not self.freeze_enhancement:
            # 适配器参数
            if hasattr(self, 'feature_adapter'):
                for param in self.feature_adapter.parameters():
                    if param.requires_grad:
                        enhancement_params.append(param)
            
            # 增强头参数
            if hasattr(self, 'enhancement_head'):
                for param in self.enhancement_head.parameters():
                    if param.requires_grad:
                        enhancement_params.append(param)
            
            # 高清旁路参数（如果启用）
            if self.use_hr_bypass:
                if hasattr(self, 'hr_bypass'):
                    for param in self.hr_bypass.parameters():
                        if param.requires_grad:
                            enhancement_params.append(param)
                if hasattr(self, 'resolution_fusion'):
                    for param in self.resolution_fusion.parameters():
                        if param.requires_grad:
                            enhancement_params.append(param)
        
        return {
            'detector': detector_params,
            'enhancement': enhancement_params
        }
    
    def print_model_summary(self):
        """打印模型摘要"""
        print("=" * 60)
        print("多任务Faster R-CNN 模型结构 (支持高清旁路)")
        print("=" * 60)
        
        # 统计参数
        total_params = 0
        trainable_params = 0
        
        print("1. 检测部分 (Faster R-CNN):")
        detector_params = sum(p.numel() for p in self.detector.parameters())
        detector_trainable = sum(p.numel() for p in self.detector.parameters() if p.requires_grad)
        print(f"   总参数: {detector_params:,}")
        print(f"   可训练参数: {detector_trainable:,}")
        
        print("\n2. 增强部分:")
        # 适配器
        adapter_params = sum(p.numel() for p in self.feature_adapter.parameters())
        adapter_trainable = sum(p.numel() for p in self.feature_adapter.parameters() if p.requires_grad)
        print(f"   适配器参数: {adapter_params:,} ({adapter_trainable:,} 可训练)")
        
        # 增强头
        enhancement_params = sum(p.numel() for p in self.enhancement_head.parameters())
        enhancement_trainable = sum(p.numel() for p in self.enhancement_head.parameters() if p.requires_grad)
        print(f"   增强头参数: {enhancement_params:,} ({enhancement_trainable:,} 可训练)")
        
        # 高清旁路（如果启用）
        if self.use_hr_bypass:
            hr_bypass_params = sum(p.numel() for p in self.hr_bypass.parameters())
            hr_bypass_trainable = sum(p.numel() for p in self.hr_bypass.parameters() if p.requires_grad)
            print(f"   高清旁路参数: {hr_bypass_params:,} ({hr_bypass_trainable:,} 可训练)")
            
            fusion_params = sum(p.numel() for p in self.resolution_fusion.parameters())
            fusion_trainable = sum(p.numel() for p in self.resolution_fusion.parameters() if p.requires_grad)
            print(f"   分辨率融合参数: {fusion_params:,} ({fusion_trainable:,} 可训练)")
        
        # 总计
        enhancement_total = adapter_params + enhancement_params
        if self.use_hr_bypass:
            enhancement_total += hr_bypass_params + fusion_params
        
        enhancement_trainable_total = adapter_trainable + enhancement_trainable
        if self.use_hr_bypass:
            enhancement_trainable_total += hr_bypass_trainable + fusion_trainable
        
        total_params = detector_params + enhancement_total
        trainable_params = detector_trainable + enhancement_trainable_total
        
        print("\n" + "=" * 60)
        print(f"模型总参数: {total_params:,}")
        print(f"可训练总参数: {trainable_params:,}")
        print(f"增强模块占比: {enhancement_total/total_params*100:.2f}%")
        print(f"Hook数量: {len(self._hook_handles)} (捕获ResNet layer1和layer4)")
        print(f"高清旁路: {'启用' if self.use_hr_bypass else '禁用'}")
        print("=" * 60)


# 创建模型的辅助函数
def create_multi_task_model(use_simple_enhancement=None, 
                           pretrained_enhancement_path=None):
    """
    创建多任务模型
    
    Args:
        use_simple_enhancement: 是否使用简易增强头，None则使用Config配置
        pretrained_enhancement_path: 预训练增强头权重路径，None则从配置读取
    
    Returns:
        model: 创建的多任务模型
    """
    # 从配置读取预训练路径
    if pretrained_enhancement_path is None:
        pretrained_enhancement_path = getattr(Config, 'PRETRAINED_ENHANCEMENT_PATH', None)
    
    # 打印配置信息
    print("\n=== 多任务模型配置 ===")
    Config.print_enhancement_config()
    
    # 创建模型
    model = MultiTaskFasterRCNN(use_simple_enhancement=use_simple_enhancement)
    
    # 加载预训练权重
    if pretrained_enhancement_path and os.path.exists(pretrained_enhancement_path):
        print(f"\n加载预训练增强权重: {pretrained_enhancement_path}")
        success = model.load_pretrained_enhancement_head(pretrained_enhancement_path)
        
        if success:
            print("✅ 预训练增强模块权重加载成功")
            # 注意：这里不设置冻结！冻结由训练阶段控制
        else:
            print("⚠️ 预训练权重加载失败，使用随机初始化")
    elif pretrained_enhancement_path:
        print(f"⚠️ 预训练权重文件不存在: {pretrained_enhancement_path}")
    else:
        print("ℹ️ 未指定预训练权重路径，使用随机初始化")
    
    return model