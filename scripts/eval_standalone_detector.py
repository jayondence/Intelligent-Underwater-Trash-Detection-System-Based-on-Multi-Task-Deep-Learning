import torch
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def test_detector():
    """测试检测器功能"""
    print("开始测试无预处理版Faster R-CNN检测系统...")
    
    try:
        from model.models.Standalone_detector_model import create_multitask_detector
        
        # 创建检测器
        detector = create_multitask_detector(num_classes=81)
        print("✓ 检测器创建成功")
        
        # 测试推理模式
        detector.eval()
        print("✓ 切换到评估模式")
        
        # 测试输入 - 使用合理的批次尺寸
        batch_size = 2
        dummy_images = torch.randn(batch_size, 3, 480, 640)  # 直接使用张量
        print(f"✓ 创建测试输入: {dummy_images.shape}")
        
        # 前向传播测试
        with torch.no_grad():
            print("开始前向传播...")
            outputs = detector(dummy_images)
            print("✓ 前向传播成功")
            
            # 检查输出
            if isinstance(outputs, list):
                print(f"检测结果数量: {len(outputs)}")
                for i, detection in enumerate(outputs):
                    print(f"  检测 {i}: {len(detection['boxes'])} 个边界框")
            else:
                print(f"输出类型: {type(outputs)}")
        
        print("\n🎉 无预处理版Faster R-CNN检测系统测试通过!")
        
        # 测试模型参数
        total_params = sum(p.numel() for p in detector.parameters())
        trainable_params = sum(p.numel() for p in detector.parameters() if p.requires_grad)
        print(f"\n模型参数统计:")
        print(f"  总参数: {total_params:,}")
        print(f"  可训练参数: {trainable_params:,}")
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_detector()