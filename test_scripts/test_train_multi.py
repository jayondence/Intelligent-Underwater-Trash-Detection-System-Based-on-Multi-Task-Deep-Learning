# test_multitask_training.py
"""
多任务模型训练测试脚本
验证所有组件能否正常协同工作
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import sys
import os

# 添加项目路径
sys.path.append('.')

def create_dummy_data(batch_size=2, image_size=256):
    """创建虚拟训练数据"""
    # 模拟图像数据 [B, 3, H, W]
    images = torch.randn(batch_size, 3, image_size, image_size)
    
    # 模拟检测目标 (FasterRCNN格式)
    det_targets = []
    for i in range(batch_size):
        # 随机生成一些边界框
        num_boxes = torch.randint(1, 3, (1,)).item()
        boxes = torch.rand(num_boxes, 4) * image_size
        boxes[:, 2:] += boxes[:, :2]  # 确保w,h>0
        
        # 随机生成标签
        labels = torch.randint(1, 10, (num_boxes,))
        
        det_targets.append({
            'boxes': boxes,
            'labels': labels
        })
    
    # 模拟增强目标 (与输入图像相同尺寸)
    enh_targets = torch.randn(batch_size, 3, image_size, image_size)
    
    return images, det_targets, enh_targets

def test_model_creation():
    """测试模型创建"""
    print("🧪 测试模型创建...")
    
    try:
        from model.models.Multitask_model import create_multitask_model
        
        # 最小配置
        cfg = {
            'model': {
                'num_classes': 10,
                'backbone': {'pretrained': False, 'freeze_stages': None},
                'detector': {'adapter_out_channels': 256},
                'enhancer': {
                    'adapter_out_channels': 256,
                    'base_channels': 32,
                    'num_upsamples': 3,
                    'use_residual': True
                }
            }
        }
        
        model = create_multitask_model(cfg=cfg, training_mode="simulate_pretrain")
        print(f"✅ 模型创建成功! 参数量: {sum(p.numel() for p in model.parameters()):,}")
        
        return model
        
    except Exception as e:
        print(f"❌ 模型创建失败: {e}")
        return None

def test_loss_function():
    """测试损失函数"""
    print("\n🧪 测试损失函数...")
    
    try:
        from losses.multitask_loss import JointMultiTaskLoss
        
        cfg = {
            'loss': {
                'multitask': {
                    'det_loss_weight': 1.0,
                    'enh_loss_weight': 0.1,
                    'consistency_weight': 0.01
                },
                'enhancer': {
                    'l1_weight': 1.0,
                    'use_perceptual': False  # 简化测试
                }
            }
        }
        
        criterion = JointMultiTaskLoss(cfg)
        print("✅ 损失函数创建成功!")
        
        return criterion
        
    except Exception as e:
        print(f"❌ 损失函数创建失败: {e}")
        return None

def test_training_step(model, criterion):
    """测试单步训练"""
    print("\n🧪 测试单步训练...")
    
    try:
        # 创建虚拟数据
        images, det_targets, enh_targets = create_dummy_data()
        
        # 创建优化器
        optimizer = optim.Adam(model.parameters(), lr=1e-4)
        
        # 训练模式
        model.train()
        
        # 前向传播
        outputs = model(images, targets=det_targets, return_aux=True)
        
        # 计算损失
        total_loss, loss_dict = criterion(
            detection_outputs=outputs['detections'],
            enhanced_image=outputs['enhanced_img'],
            targets=det_targets,
            original_features=outputs.get('original_features'),
            enhanced_features=outputs.get('enhanced_features')
        )
        
        # 反向传播
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        
        print(f"✅ 单步训练成功!")
        print(f"   总损失: {total_loss.item():.4f}")
        print(f"   检测损失: {loss_dict['detection']:.4f}")
        print(f"   增强损失: {loss_dict['enhancement']:.4f}")
        print(f"   一致性损失: {loss_dict['consistency']:.4f}")
        
        return True
        
    except Exception as e:
        print(f"❌ 训练步骤失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_trainer_integration():
    """测试训练器集成"""
    print("\n🧪 测试训练器集成...")
    
    try:
        from engines.multitask_trainer import Trainer
        
        # 创建模型和损失函数
        model = test_model_creation()
        criterion = test_loss_function()
        
        if model is None or criterion is None:
            return False
        
        # 创建训练器
        optimizer = optim.Adam(model.parameters(), lr=1e-4)
        trainer = Trainer(model, optimizer, criterion, device='cpu')
        
        print("✅ 训练器创建成功!")
        
        # 测试虚拟数据加载器
        class DummyDataLoader:
            def __init__(self):
                self.batch_size = 2
                
            def __len__(self):
                return 5  # 5个batch
                
            def __iter__(self):
                for i in range(5):
                    yield create_dummy_data()
        
        # 测试一个epoch
        dummy_loader = DummyDataLoader()
        train_metrics = trainer.train_epoch(dummy_loader, epoch=1, log_interval=2)
        
        print("✅ 训练器epoch测试成功!")
        print(f"   Epoch结果: {train_metrics}")
        
        return True
        
    except Exception as e:
        print(f"❌ 训练器集成测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主测试函数"""
    print("🚀 开始多任务模型训练测试...")
    
    # 测试1: 模型创建
    model = test_model_creation()
    if model is None:
        return
    
    # 测试2: 损失函数
    criterion = test_loss_function()
    if criterion is None:
        return
    
    # 测试3: 单步训练
    training_ok = test_training_step(model, criterion)
    if not training_ok:
        return
    
    # 测试4: 训练器集成
    trainer_ok = test_trainer_integration()
    
    if trainer_ok:
        print("\n🎉 所有训练测试通过! 系统可以正常运行训练流程。")
    else:
        print("\n❌ 训练测试失败，请检查上述错误信息。")

if __name__ == "__main__":
    main()