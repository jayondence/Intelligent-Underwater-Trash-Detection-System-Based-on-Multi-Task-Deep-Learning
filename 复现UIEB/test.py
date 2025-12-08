# config_test.py
from enhancement_config import EnhancementConfig
from independent_enhancement_model import create_enhancement_model

def test_config_passing():
    """测试配置是否正确传递"""
    print("=" * 60)
    print("配置传递测试")
    print("=" * 60)
    
    # 打印原始配置
    print("原始配置:")
    print(f"USE_PERCEPTUAL_LOSS: {EnhancementConfig.USE_PERCEPTUAL_LOSS}")
    print(f"PERCEPTUAL_LOSS_WEIGHT: {EnhancementConfig.PERCEPTUAL_LOSS_WEIGHT}")
    print(f"ENHANCED_PERCEPTUAL_LOSS: {EnhancementConfig.ENHANCED_PERCEPTUAL_LOSS}")
    print(f"ENHANCED_PERCEPTUAL_WEIGHT: {EnhancementConfig.ENHANCED_PERCEPTUAL_WEIGHT}")
    print(f"USE_GRADIENT_LOSS: {EnhancementConfig.USE_GRADIENT_LOSS}")
    print(f"GRADIENT_LOSS_WEIGHT: {EnhancementConfig.GRADIENT_LOSS_WEIGHT}")
    
    print("\n" + "=" * 60)
    print("创建模型测试")
    print("=" * 60)
    
    # 创建模型并检查
    model = create_enhancement_model()
    
    print("\n模型属性检查:")
    if hasattr(model, 'use_perceptual_loss'):
        print(f"✓ model.use_perceptual_loss: {model.use_perceptual_loss}")
    else:
        print("✗ model没有use_perceptual_loss属性")
    
    if hasattr(model, 'use_gradient_loss'):
        print(f"✓ model.use_gradient_loss: {model.use_gradient_loss}")
    else:
        print("✗ model没有use_gradient_loss属性")
    
    if hasattr(model, 'enhancement_loss'):
        print(f"✓ model有enhancement_loss属性")
        if model.enhancement_loss is not None:
            if hasattr(model.enhancement_loss, 'use_perceptual_loss'):
                print(f"✓ 损失模块use_perceptual_loss: {model.enhancement_loss.use_perceptual_loss}")
            if hasattr(model.enhancement_loss, 'use_gradient_loss'):
                print(f"✓ 损失模块use_gradient_loss: {model.enhancement_loss.use_gradient_loss}")
    else:
        print("✗ model没有enhancement_loss属性")
    
    print("=" * 60)

if __name__ == "__main__":
    test_config_passing()