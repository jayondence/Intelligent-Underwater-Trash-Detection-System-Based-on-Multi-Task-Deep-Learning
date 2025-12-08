import torch
import torch.nn as nn
import torch.nn.functional as F

# 临时创建测试用的模型
class DebugMultiTaskFasterRCNN(nn.Module):
    """
    调试版本的多任务Faster R-CNN模型
    """
    
    def __init__(self, num_classes=23, use_simple_enhancement=False):
        super().__init__()
        
        import torchvision
        from torchvision.models.detection import FasterRCNN
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
        
        print(f"创建调试多任务模型...")
        
        # 1. 创建完整的Faster R-CNN模型
        self.detector = torchvision.models.detection.fasterrcnn_resnet50_fpn(
            weights=None,  # 不使用预训练权重以加快速度
            min_size=800,
            max_size=1333
        )
        
        # 替换分类头
        in_features = self.detector.roi_heads.box_predictor.cls_score.in_features
        self.detector.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        
        # 2. 使用你的增强头
        from enhancement_head import LightweightEnhancementHead, SimpleEnhancementHead
        if use_simple_enhancement:
            self.enhancement_head = SimpleEnhancementHead(input_channels=256)
        else:
            self.enhancement_head = LightweightEnhancementHead(input_channels=256)
        
        # 3. Hook相关变量
        self._features = None
        self._hook_handle = None
        
        # 4. 训练控制
        self.freeze_enhancement = False
        self.return_enhanced = True
        
        # 5. 注册hook
        self._register_hook()
        
        print("调试模型创建完成\n")
    
    def _backbone_hook(self, module, input, output):
        """
        Backbone的前向hook函数 - 调试版本
        """
        print("=" * 70)
        print("🎯 HOOK被调用！捕获到特征")
        print("=" * 70)
        
        # 保存特征
        self._features = output
        
        # 详细打印特征信息
        print(f"⚡ Hook接收到的特征类型: {type(output)}")
        
        if isinstance(output, dict):
            print(f"📊 特征字典，包含 {len(output)} 个键值对:")
            print(f"   字典键: {list(output.keys())}")
            
            for k, v in output.items():
                print(f"\n   🔑 键 '{k}':")
                print(f"     张量形状: {v.shape}")
                print(f"     数据类型: {v.dtype}")
                print(f"     设备: {v.device}")
                
                if torch.is_tensor(v):
                    print(f"     最小值: {v.min().item():.4f}")
                    print(f"     最大值: {v.max().item():.4f}")
                    print(f"     平均值: {v.mean().item():.4f}")
        else:
            print(f"📊 特征张量形状: {output.shape}")
        
        print("=" * 70)
        
        return output
    
    def _register_hook(self):
        """注册hook"""
        if self._hook_handle is not None:
            self._hook_handle.remove()
        
        self._hook_handle = self.detector.backbone.register_forward_hook(
            self._backbone_hook
        )
        
        print("✅ Hook已注册到backbone")
    
    def clear_features(self):
        """清空保存的特征"""
        self._features = None
    
    def forward(self, images, targets=None):
        """
        前向传播 - 调试版本
        """
        print("\n" + "=" * 70)
        print("🚀 开始前向传播")
        print("=" * 70)
        
        # 清空前一次的特征
        self.clear_features()
        
        # 打印输入信息
        print(f"📥 输入信息:")
        print(f"   图像数量: {len(images)}")
        for i, img in enumerate(images):
            print(f"   图像{i}形状: {img.shape}")
        
        # 获取原始图像尺寸
        input_size = images[0].shape[-2:]  # (H, W)
        print(f"   原始图像尺寸: {input_size}")
        
        # 1. 获取检测结果（这会触发hook）
        print(f"\n🔍 调用detector...")
        detections = self.detector(images)
        print(f"✅ detector调用完成")
        
        # 2. 检查hook捕获的特征
        if self._features is not None:
            print(f"\n📋 Hook捕获的特征:")
            
            if isinstance(self._features, dict):
                for k, v in self._features.items():
                    print(f"   {k}: {v.shape}")
            else:
                print(f"   特征: {self._features.shape}")
        else:
            print(f"\n⚠️  警告：Hook未捕获到特征！")
        
        # 3. 使用增强头 - 关键修改：传递target_size参数
        print(f"\n🎨 调用增强头...")
        if self._features is not None:
            print(f"   将特征传递给增强头")
            print(f"   传递的target_size: {input_size}")
            
            # 修改这里：传递target_size参数
            enhanced_images = self.enhancement_head(self._features, target_size=input_size)
            print(f"   ✅ 增强头输出形状: {enhanced_images.shape}")
            
            # 4. 分析尺寸变化
            print(f"\n📐 尺寸分析:")
            print(f"   原始图像尺寸: {images[0].shape[-2:]}")
            print(f"   增强图像尺寸: {enhanced_images.shape[-2:]}")
            
            # 计算比例
            orig_h, orig_w = images[0].shape[-2:]
            enh_h, enh_w = enhanced_images.shape[-2:]
            scale_h = enh_h / orig_h
            scale_w = enh_w / orig_w
            
            print(f"   高度比例: {enh_h}/{orig_h} = {scale_h:.2f}x")
            print(f"   宽度比例: {enh_w}/{orig_w} = {scale_w:.2f}x")
            
            if abs(scale_h - 1.0) > 0.01 or abs(scale_w - 1.0) > 0.01:
                print(f"   ⚠️  警告：增强图像尺寸与原始图像不一致！")
                print(f"   💡 建议：需要调整增强头的上采样比例")
            else:
                print(f"   ✅ 增强图像尺寸匹配原始图像")
            
            return detections, enhanced_images
        else:
            print(f"   ❌ 无法调用增强头：没有特征")
            return detections


def test_with_different_sizes():
    """测试不同尺寸的图像"""
    print("\n" + "=" * 80)
    print("🧪 测试不同尺寸的图像")
    print("=" * 80)
    
    # 创建模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    model = DebugMultiTaskFasterRCNN(use_simple_enhancement=False)
    model.to(device)
    model.eval()
    
    # 测试不同尺寸
    test_sizes = [
        (480, 270),  # 你遇到的尺寸
        (800, 800),  # 标准尺寸
        (600, 400),  # 中等尺寸
        (300, 300),  # 小尺寸
    ]
    
    for i, (H, W) in enumerate(test_sizes):
        print(f"\n\n" + "=" * 70)
        print(f"测试 {i+1}: 图像尺寸 {H}x{W}")
        print("=" * 70)
        
        # 创建测试图像
        images = [torch.randn(3, H, W).to(device) for _ in range(2)]
        
        # 前向传播
        with torch.no_grad():
            outputs = model(images)
        
        # 休息一下
        print("\n等待3秒继续...")
        import time
        time.sleep(3)


def test_enhancement_head_directly():
    """直接测试增强头"""
    print("\n" + "=" * 80)
    print("🔧 直接测试增强头")
    print("=" * 80)
    
    from enhancement_head import LightweightEnhancementHead, SimpleEnhancementHead
    
    # 创建增强头
    print("创建LightweightEnhancementHead...")
    head = LightweightEnhancementHead(input_channels=256)
    
    # 测试不同的输入特征尺寸
    test_cases = [
        # (特征尺寸, 原始图像尺寸)
        {
            'features': {
                '0': torch.randn(2, 256, 336, 192),  # P2特征
                '3': torch.randn(2, 256, 42, 24),    # P5特征
            },
            'target_size': (480, 270)  # 原始图像尺寸
        },
        {
            'features': {
                '0': torch.randn(2, 256, 200, 200),
                '3': torch.randn(2, 256, 25, 25),
            },
            'target_size': (800, 800)
        },
        {
            'features': {
                '0': torch.randn(2, 256, 304, 200),
                '3': torch.randn(2, 256, 38, 25),
            },
            'target_size': (600, 400)
        }
    ]
    
    for i, test_case in enumerate(test_cases):
        features = test_case['features']
        target_size = test_case['target_size']
        
        print(f"\n测试 {i+1}:")
        print(f"  输入特征['0']: {features['0'].shape}")
        print(f"  输入特征['3']: {features['3'].shape}")
        print(f"  目标尺寸: {target_size}")
        
        # 运行增强头 - 传递target_size
        output = head(features, target_size=target_size)
        print(f"  增强头输出: {output.shape}")
        
        # 验证尺寸
        out_h, out_w = output.shape[-2:]
        tgt_h, tgt_w = target_size
        
        if out_h == tgt_h and out_w == tgt_w:
            print(f"  ✅ 输出尺寸匹配目标尺寸")
        else:
            print(f"  ❌ 输出尺寸不匹配: {out_h}x{out_w} != {tgt_h}x{tgt_w}")


def test_training_mode():
    """测试训练模式"""
    print("\n" + "=" * 80)
    print("🏋️ 测试训练模式")
    print("=" * 80)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = DebugMultiTaskFasterRCNN(use_simple_enhancement=True)
    model.to(device)
    model.train()
    
    # 创建训练数据
    image = torch.randn(3, 480, 270).to(device)
    target = {
        'boxes': torch.tensor([[100, 100, 200, 200]]).float().to(device),
        'labels': torch.tensor([1]).to(device)
    }
    
    print(f"创建训练数据:")
    print(f"  图像尺寸: {image.shape}")
    print(f"  标注框: {target['boxes'].shape}")
    
    # 前向传播
    print(f"\n开始训练前向传播...")
    with torch.enable_grad():
        loss_dict = model.detector([image], [target])
    
    print(f"\n训练损失:")
    for k, v in loss_dict.items():
        print(f"  {k}: {v.item():.4f}")


def analyze_enhancement_head_structure():
    """分析增强头结构"""
    print("\n" + "=" * 80)
    print("🔬 分析增强头结构")
    print("=" * 80)
    
    from enhancement_head import LightweightEnhancementHead
    
    head = LightweightEnhancementHead(input_channels=256)
    
    print("增强头层结构:")
    print("-" * 40)
    
    # 打印特征融合层
    print("1. 特征融合层 (feature_fusion):")
    for i, layer in enumerate(head.feature_fusion):
        print(f"   层 {i}: {layer}")
    
    print("\n2. 解码器 (decoder):")
    for i, layer in enumerate(head.decoder):
        print(f"   层 {i}: {layer}")
    
    print("\n3. 参数统计:")
    total_params = sum(p.numel() for p in head.parameters())
    print(f"   总参数: {total_params:,}")
    
    # 分析PixelShuffle的上采样效果
    print("\n4. PixelShuffle上采样分析:")
    print("   PixelShuffle(2): 输入通道数 → 输入通道数/4，空间尺寸×2")
    print("   例子: [B, 64, H, W] → PixelShuffle(2) → [B, 16, 2H, 2W]")
    
    # 模拟计算
    print("\n5. 模拟数据流:")
    # 假设输入特征尺寸为[2, 256, 336, 192]（对应480×270图像）
    input_feat = torch.randn(2, 256, 336, 192)
    
    # 特征融合
    high_res = input_feat
    low_res = torch.randn(2, 256, 42, 24)  # 对应的低分辨率特征
    low_res_up = F.interpolate(low_res, size=(336, 192), mode='bilinear')
    fused = torch.cat([high_res, low_res_up], dim=1)  # [2, 512, 336, 192]
    
    print(f"   输入特征: {input_feat.shape}")
    print(f"   融合后: {fused.shape}")
    
    # 经过feature_fusion
    # [2, 512, 336, 192] → [2, 128, 336, 192]
    
    # 解码器处理
    # 层0: Conv2d(128, 64) → [2, 64, 336, 192]
    # 层1: PixelShuffle(2) → [2, 16, 672, 384]  (2倍上采样)
    # 层2: Conv2d(16, 16) → [2, 16, 672, 384]
    # 层3: PixelShuffle(2) → [2, 4, 1344, 768]  (2倍上采样)
    # 层4: Conv2d(4, 12) → [2, 12, 1344, 768]
    # 层5: PixelShuffle(2) → [2, 3, 2688, 1536] (2倍上采样)
    # 层6: Conv2d(3, 3) → [2, 3, 2688, 1536]
    
    print(f"   最终输出: 约 [2, 3, 2688, 1536]")
    print(f"   这比480×270大了很多倍！")


def main():
    """主测试函数"""
    print("=" * 80)
    print("🤖 多任务模型增强头尺寸调试工具")
    print("=" * 80)
    
    # 分析增强头结构
    analyze_enhancement_head_structure()
    
    print("\n" + "=" * 80)
    
    # 直接测试增强头
    test_enhancement_head_directly()
    
    print("\n" + "=" * 80)
    
    # 测试完整模型
    test_with_different_sizes()
    
    print("\n" + "=" * 80)
    print("✅ 所有测试完成！")
    print("=" * 80)


if __name__ == "__main__":
    main()