# check_weight_values.py
import torch
from models.multitask_model import MultiTaskModel

def check_weight_values():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("=== 权重数值分析 ===")
    
    # 加载模型
    model = MultiTaskModel(num_classes=1)
    ckpt = torch.load('checkpoints/best.pth', map_location=device)
    model_state_dict = {k: v for k, v in ckpt['model_state'].items() 
                       if not k.startswith('grid_')}
    model.load_state_dict(model_state_dict, strict=False)
    
    # 分析检测头权重
    print("检测头权重分析:")
    obj_weight = model.detector.obj.weight.data
    obj_bias = model.detector.obj.bias.data
    print(f"  obj.weight: {obj_weight.min().item():.3f}~{obj_weight.max().item():.3f}, 均值: {obj_weight.mean().item():.3f}")
    print(f"  obj.bias: {obj_bias.item():.3f}")
    
    # 分析backbone权重
    print("\nBackbone权重分析:")
    for name, param in model.backbone.named_parameters():
        print(f"  {name}: {param.data.min().item():.3f}~{param.data.max().item():.3f}, 均值: {param.data.mean().item():.3f}")
    
    # 检查是否有异常大的权重
    print("\n异常权重检查:")
    for name, param in model.named_parameters():
        if param.data.abs().max() > 100:  # 如果权重绝对值大于100
            print(f"  ⚠️  {name}: 范围 {param.data.min().item():.3f}~{param.data.max().item():.3f}")

if __name__ == '__main__':
    check_weight_values()