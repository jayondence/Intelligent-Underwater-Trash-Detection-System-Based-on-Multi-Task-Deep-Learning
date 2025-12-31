import torch
import torchvision
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import MultiScaleRoIAlign
import torch.nn as nn
from configs.detection_config import Config


def create_faster_rcnn_model(pretrained=True):
    """
    创建Faster R-CNN模型
    
    Args:
        pretrained: 是否加载预训练权重
    
    Returns:
        Faster R-CNN模型
    """
    # 方案1: 使用预训练的ResNet50-FPN骨干网络（推荐）
    if pretrained:
        # 加载在COCO上预训练的模型
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
            weights='DEFAULT',
            min_size=Config.MIN_SIZE,
            max_size=Config.MAX_SIZE
        )
        
        # 获取输入特征数
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        
        # 替换分类头以适应我们的类别数
        model.roi_heads.box_predictor = FastRCNNPredictor(
            in_features,
            Config.NUM_CLASSES
        )
    
    else:
        # 方案2: 直接使用同样的架构，但不加载预训练权重
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
            weights=None,
            min_size=Config.MIN_SIZE,
            max_size=Config.MAX_SIZE
        )
        
        # 获取输入特征数
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        
        # 替换分类头以适应我们的类别数
        model.roi_heads.box_predictor = FastRCNNPredictor(
            in_features,
            Config.NUM_CLASSES
        )
    
    return model


def load_pretrained_model(model_path):
    """
    加载已训练的模型
    
    Args:
        model_path: 模型文件路径
    
    Returns:
        加载的模型
    """
    # 创建模型结构（使用同样的预训练骨干网络）
    model = create_faster_rcnn_model(pretrained=False)
    
    # 加载检查点
    checkpoint = torch.load(model_path, map_location=Config.DEVICE,weights_only=False)
    
    # 加载状态字典
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(Config.DEVICE)
    model.eval()
    
    print(f"模型已从 {model_path} 加载")
    
    return model

def save_model(model, optimizer, epoch, loss, mAP=None, is_best=False):
    """
    保存模型检查点
    
    Args:
        model: 模型
        optimizer: 优化器
        epoch: 当前轮数
        loss: 当前损失
        mAP: 当前mAP分数
        is_best: 是否是最佳模型
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'mAP': mAP,
        'config': {
            'num_classes': Config.NUM_CLASSES,
            'class_names': Config.CLASS_NAMES
        }
    }
    
    # 保存常规检查点
    torch.save(checkpoint, Config.MODEL_SAVE_PATH)
    
    # 如果是最佳模型，额外保存
    if is_best:
        torch.save(checkpoint, Config.BEST_MODEL_PATH)
        print(f"最佳模型已保存到: {Config.BEST_MODEL_PATH}")
    
    print(f"模型已保存到: {Config.MODEL_SAVE_PATH}")


def print_model_summary(model):
    """打印模型摘要"""
    print("=" * 50)
    print("Faster R-CNN 模型结构")
    print("=" * 50)
    
    total_params = 0
    trainable_params = 0
    
    for name, param in model.named_parameters():
        num_params = param.numel()
        total_params += num_params
        
        if param.requires_grad:
            trainable_params += num_params
            print(f"{name}: {param.shape} (可训练)")
        else:
            print(f"{name}: {param.shape} (冻结)")
    
    print("=" * 50)
    print(f"总参数: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
    print(f"冻结参数: {total_params - trainable_params:,}")
    print("=" * 50)
    print("=" * 50)


if __name__ == "__main__":
    # 测试模型创建
    model = create_faster_rcnn_model(pretrained=True)
    model.to(Config.DEVICE)
    print_model_summary(model)
    
    # 测试模型前向传播
    dummy_input = torch.randn(1, 3, 800, 800).to(Config.DEVICE)
    with torch.no_grad():
        output = model([dummy_input])
    
    print(f"输出类型: {type(output)}")
    print(f"输出长度: {len(output)}")
    print(f"预测框数量: {len(output[0]['boxes'])}")