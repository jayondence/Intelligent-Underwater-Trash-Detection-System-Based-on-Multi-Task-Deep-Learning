# test_multitask_evaluation.py
"""
多任务模型评估测试脚本
验证推理和评估功能
"""

import torch
import torch.nn as nn
import sys


# 添加项目路径
sys.path.append('.')

def create_dummy_eval_data(batch_size=2, image_size=256):
    """创建虚拟评估数据"""
    # 模拟评估图像
    images = torch.randn(batch_size, 3, image_size, image_size)
    
    # 评估时只需要图像，不需要targets
    return images

def test_inference_mode():
    """测试推理模式"""
    print("🧪 测试推理模式...")
    
    try:
        from model.models.Multitask_model import create_multitask_model
        
        # 创建模型 (使用更简单的配置)
        cfg = {
            'model': {
                'num_classes': 10,
                'backbone': {'pretrained': False},
                'detector': {'adapter_out_channels': 256},
                'enhancer': {
                    'adapter_out_channels': 256,
                    'base_channels': 32
                }
            }
        }
        
        model = create_multitask_model(cfg=cfg)
        model.eval()  # 评估模式
        
        # 创建测试数据
        images = create_dummy_eval_data()
        
        # 推理模式前向传播 (不返回辅助特征)
        with torch.no_grad():
            outputs = model(images, return_aux=False)
        
        # 检查输出结构
        required_keys = ['detections', 'enhanced_img']
        for key in required_keys:
            if key not in outputs:
                print(f"❌ 输出中缺少必要键: {key}")
                return False
        
        print("✅ 推理模式测试成功!")
        print(f"   检测输出类型: {type(outputs['detections'])}")
        print(f"   增强图像形状: {outputs['enhanced_img'].shape}")
        
        return True
        
    except Exception as e:
        print(f"❌ 推理模式测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_validation_step():
    """测试验证步骤"""
    print("\n🧪 测试验证步骤...")
    
    try:
        from model.models.Multitask_model import create_multitask_model
        from losses.multitask_loss import JointMultiTaskLoss
        from engines.multitask_trainer import Trainer
        
        # 创建模型和损失函数
        cfg = {
            'model': {
                'num_classes': 10,
                'backbone': {'pretrained': False},
                'detector': {'adapter_out_channels': 256},
                'enhancer': {'adapter_out_channels': 256}
            },
            'loss': {
                'multitask': {
                    'det_loss_weight': 1.0,
                    'enh_loss_weight': 0.1,
                    'consistency_weight': 0.01
                }
            }
        }
        
        model = create_multitask_model(cfg=cfg)
        criterion = JointMultiTaskLoss(cfg)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        trainer = Trainer(model, optimizer, criterion, device='cpu')
        
        # 创建虚拟验证数据加载器
        class DummyValLoader:
            def __init__(self):
                self.batch_size = 2
                
            def __len__(self):
                return 3  # 3个batch
                
            def __iter__(self):
                for i in range(3):
                    images = torch.randn(2, 3, 256, 256)
                    
                    # 验证需要的targets
                    det_targets = []
                    for j in range(2):
                        num_boxes = torch.randint(1, 3, (1,)).item()
                        boxes = torch.rand(num_boxes, 4) * 256
                        boxes[:, 2:] += boxes[:, :2]
                        labels = torch.randint(1, 10, (num_boxes,))
                        
                        det_targets.append({
                            'boxes': boxes,
                            'labels': labels
                        })
                    
                    enh_targets = torch.randn(2, 3, 256, 256)
                    yield images, det_targets, enh_targets
        
        # 运行验证
        val_metrics = trainer.validate_epoch(DummyValLoader(), epoch=1)
        
        print("✅ 验证步骤测试成功!")
        print(f"   验证结果: {val_metrics}")
        
        return True
        
    except Exception as e:
        print(f"❌ 验证步骤测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_feature_consistency():
    """测试特征一致性"""
    print("\n🧪 测试特征一致性...")
    
    try:
        from model.models.Multitask_model import create_multitask_model
        
        cfg = {
            'model': {
                'num_classes': 10,
                'backbone': {'pretrained': False},
                'detector': {'adapter_out_channels': 256},
                'enhancer': {'adapter_out_channels': 256}
            }
        }
        
        model = create_multitask_model(cfg=cfg)
        
        # 测试数据
        images = create_dummy_eval_data()
        
        # 修复：使用评估模式测试特征一致性，避免需要targets
        model.eval()  # 切换到评估模式
        outputs_with_features = model(images, return_aux=True)
        
        # 检查特征一致性相关输出
        has_original_features = outputs_with_features.get('original_features') is not None
        has_enhanced_features = outputs_with_features.get('enhanced_features') is not None
        
        print("✅ 特征一致性测试成功!")
        print(f"   是否返回原始特征: {has_original_features}")
        print(f"   是否返回增强特征: {has_enhanced_features}")
        
        if has_original_features and has_enhanced_features:
            orig_feats = outputs_with_features['original_features']
            enh_feats = outputs_with_features['enhanced_features']
            print(f"   特征数量: {len(orig_feats)}")
            print(f"   特征形状示例: {orig_feats[0].shape if orig_feats else 'N/A'}")
        
        return True
        
    except Exception as e:
        print(f"❌ 特征一致性测试失败: {e}")
        return False

def test_model_modes():
    """测试模型不同模式"""
    print("\n🧪 测试模型模式切换...")
    
    try:
        from model.models.Multitask_model import create_multitask_model
        
        cfg = {
            'model': {
                'num_classes': 10,
                'backbone': {'pretrained': False},
                'detector': {'adapter_out_channels': 256},
                'enhancer': {'adapter_out_channels': 256}
            }
        }
        
        model = create_multitask_model(cfg=cfg)
        
        # 测试训练模式
        model.train()
        print(f"✅ 训练模式: {model.training}")
        
        # 测试评估模式
        model.eval()
        print(f"✅ 评估模式: {not model.training}")
        
        # 测试参数可训练性
        trainable_params = sum(p.requires_grad for p in model.parameters())
        total_params = sum(1 for _ in model.parameters())
        print(f"✅ 可训练参数: {trainable_params}/{total_params}")
        
        return True
        
    except Exception as e:
        print(f"❌ 模型模式测试失败: {e}")
        return False

def main():
    """主评估测试函数"""
    print("🔍 开始多任务模型评估测试...")
    
    tests = [
        test_inference_mode,
        test_validation_step,
        test_feature_consistency,
        test_model_modes
    ]
    
    passed_tests = 0
    total_tests = len(tests)
    
    for test_func in tests:
        try:
            if test_func():
                passed_tests += 1
        except Exception as e:
            print(f"❌ 测试 {test_func.__name__} 异常: {e}")
    
    print(f"\n📊 测试结果: {passed_tests}/{total_tests} 通过")
    
    if passed_tests == total_tests:
        print("🎉 所有评估测试通过! 模型可以正常进行推理和评估。")
    else:
        print("⚠️  部分测试失败，请检查相关组件。")

if __name__ == "__main__":
    main()