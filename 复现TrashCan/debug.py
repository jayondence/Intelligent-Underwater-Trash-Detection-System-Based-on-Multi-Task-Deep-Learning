# quick_test_load.py
import torch
import os

def test_load_with_different_methods(model_path):
    """测试不同的模型加载方法"""
    print(f"测试加载模型: {model_path}")
    print(f"文件存在: {os.path.exists(model_path)}")
    
    if not os.path.exists(model_path):
        print("模型文件不存在")
        return
    
    # 方法1: 直接尝试加载（可能会失败）
    print("\n方法1: 直接加载...")
    try:
        checkpoint = torch.load(model_path)
        print(f"✓ 直接加载成功")
        print(f"  检查点类型: {type(checkpoint)}")
        if isinstance(checkpoint, dict):
            print(f"  检查点键值: {checkpoint.keys()}")
    except Exception as e:
        print(f"✗ 直接加载失败: {e}")
    
    # 方法2: 指定设备
    print("\n方法2: 指定设备加载...")
    try:
        checkpoint = torch.load(model_path, map_location='cpu')
        print(f"✓ 指定设备加载成功")
    except Exception as e:
        print(f"✗ 指定设备加载失败: {e}")
    
    # 方法3: 对于PyTorch 2.6+
    print("\n方法3: 使用weights_only=False...")
    try:
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
        print(f"✓ weights_only=False 加载成功")
    except Exception as e:
        print(f"✗ weights_only=False 加载失败: {e}")
    
    # 方法4: 添加安全全局变量
    print("\n方法4: 添加安全全局变量...")
    try:
        import numpy.core.multiarray
        import torch.serialization
        torch.serialization.add_safe_globals([numpy.core.multiarray.scalar])
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
        print(f"✓ 安全模式加载成功")
    except Exception as e:
        print(f"✗ 安全模式加载失败: {e}")

if __name__ == "__main__":
    # 测试路径
    test_paths = [
        "checkpoints/faster_rcnn_trashcan.pth",
        "checkpoints/faster_rcnn_trashcan_best.pth"
    ]
    
    for path in test_paths:
        if os.path.exists(path):
            test_load_with_different_methods(path)
            break
    else:
        print("没有找到模型文件，请先训练模型")