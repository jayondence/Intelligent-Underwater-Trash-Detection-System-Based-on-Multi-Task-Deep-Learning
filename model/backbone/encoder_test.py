import torch
import torch.nn as nn
from shared_encoder import SharedEncoder

def test_shared_encoder():
    """测试共享编码器的基本功能"""
    print("=" * 60)
    print("共享编码器测试")
    print("=" * 60)
    
    # 测试配置
    batch_size = 2
    input_channels = 3
    input_height = 640
    input_width = 640
    
    # 1. 测试不同配置的编码器
    test_configs = [
        {"name": "全参数训练", "pretrained": True, "freeze_stages": None},
        {"name": "预训练-冻结深层", "pretrained": True, "freeze_stages": [3, 4]},
        {"name": "随机初始化", "pretrained": False, "freeze_stages": None},
    ]
    
    for config in test_configs:
        print(f"\n▶ 测试配置: {config['name']}")
        print(f"  - pretrained: {config['pretrained']}")
        print(f"  - freeze_stages: {config['freeze_stages']}")
        
        # 创建编码器实例
        encoder = SharedEncoder(
            pretrained=config['pretrained'],
            freeze_stages=config['freeze_stages']
        )
        encoder.eval()  # 设置为评估模式
        
        # 创建测试输入
        dummy_input = torch.randn(batch_size, input_channels, input_height, input_width)
        print(f"  - 输入形状: {dummy_input.shape}")
        
        # 前向传播测试
        with torch.no_grad():
            features = encoder(dummy_input)
        
        # 检查输出特征
        print("  - 输出特征:")
        for layer_name, feature in features.items():
            print(f"    {layer_name}: {feature.shape}")
            
        # 检查梯度要求
        print("  - 参数梯度状态:")
        total_params = 0
        trainable_params = 0
        for name, param in encoder.named_parameters():
            total_params += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()
                # print(f"    ✓ {name}: 可训练")
            # else:
            #     print(f"    ✗ {name}: 冻结")
                
        print(f"  - 参数统计: 可训练 {trainable_params:,} / 总参数 {total_params:,} "
              f"({trainable_params/total_params*100:.1f}%)")
    
    # 2. 测试接口方法
    print(f"\n▶ 测试接口方法")
    encoder = SharedEncoder(pretrained=True)
    
    # 测试通道数获取
    channels = encoder.get_output_channels()
    print(f"  - 输出通道数: {channels}")
    
    # 测试形状计算
    input_shape = (input_channels, input_height, input_width)
    output_shapes = encoder.get_output_shapes(input_shape)
    print(f"  - 输出形状预测:")
    for layer, shape in output_shapes.items():
        print(f"    {layer}: {shape}")
    
    # 3. 测试冻结/解冻功能
    print(f"\n▶ 测试冻结解冻功能")
    encoder = SharedEncoder(pretrained=True, freeze_stages=[3, 4])
    print(f"  - 初始冻结状态: {encoder.get_freeze_info()}")
    
    # 检查冻结参数
    frozen_params = sum(1 for p in encoder.parameters() if not p.requires_grad)
    print(f"  - 冻结参数数量: {frozen_params}")
    
    # 解冻所有参数
    encoder.unfreeze_all()
    print(f"  - 解冻后状态: {encoder.get_freeze_info()}")
    
    # 检查解冻后参数
    trainable_params = sum(1 for p in encoder.parameters() if p.requires_grad)
    total_params = sum(1 for p in encoder.parameters())
    print(f"  - 解冻后可训练参数: {trainable_params}/{total_params}")
    
    # 4. 测试实际特征内容
    print(f"\n▶ 测试特征内容")
    encoder = SharedEncoder(pretrained=True)
    dummy_input = torch.randn(1, 3, 224, 224)
    
    with torch.no_grad():
        features = encoder(dummy_input)
    
    # 检查特征统计信息
    print("  - 特征统计:")
    for layer_name, feature in features.items():
        print(f"    {layer_name}: shape={feature.shape}, "
              f"mean={feature.mean().item():.4f}, "
              f"std={feature.std().item():.4f}, "
              f"min={feature.min().item():.4f}, "
              f"max={feature.max().item():.4f}")
    
    print(f"\n✅ 所有测试完成！共享编码器功能正常。")

def test_memory_usage():
    """测试内存使用情况"""
    print(f"\n" + "=" * 60)
    print("内存使用测试")
    print("=" * 60)
    
    # 测试不同批大小下的内存使用
    batch_sizes = [1, 2, 4, 8]
    input_size = 640
    
    encoder = SharedEncoder(pretrained=True)
    encoder.eval()
    
    print("批大小 | 输入形状 | 峰值内存(MB)")
    print("-" * 40)
    
    for batch_size in batch_sizes:
        # 清除GPU缓存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        
        dummy_input = torch.randn(batch_size, 3, input_size, input_size)
        
        if torch.cuda.is_available():
            encoder = encoder.cuda()
            dummy_input = dummy_input.cuda()
        
        with torch.no_grad():
            features = encoder(dummy_input)
        
        if torch.cuda.is_available():
            memory_used = torch.cuda.max_memory_allocated() / 1024 / 1024
            print(f"{batch_size:6d} | {dummy_input.shape} | {memory_used:12.1f}")
        else:
            print(f"{batch_size:6d} | {dummy_input.shape} |      CPU模式")

if __name__ == "__main__":
    # 运行基本功能测试
    test_shared_encoder()
    
    # 运行内存测试（如果有GPU）
    if torch.cuda.is_available():
        test_memory_usage()
    else:
        print("\n⚠ 未检测到GPU，跳过内存测试")