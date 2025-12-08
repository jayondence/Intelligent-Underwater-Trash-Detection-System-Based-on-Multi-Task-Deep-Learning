# debug_simple.py
import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn
import numpy as np

# 创建一个小测试
def test_model_behavior():
    print("测试Faster R-CNN模型行为...")
    
    # 创建模型
    model = fasterrcnn_resnet50_fpn(weights='DEFAULT')
    model.eval()
    
    # 创建虚拟数据
    images = [torch.rand(3, 300, 400), torch.rand(3, 350, 450)]
    targets = [
        {
            'boxes': torch.tensor([[50, 50, 150, 150], [200, 200, 250, 250]], dtype=torch.float32),
            'labels': torch.tensor([1, 2], dtype=torch.int64)
        },
        {
            'boxes': torch.tensor([[30, 30, 130, 130]], dtype=torch.float32),
            'labels': torch.tensor([3], dtype=torch.int64)
        }
    ]
    
    print("\n1. 测试训练模式:")
    model.train()
    with torch.no_grad():
        loss_output = model(images, targets)
    print(f"训练模式输出类型: {type(loss_output)}")
    
    if isinstance(loss_output, dict):
        print("输出是字典，键值:", loss_output.keys())
        for k, v in loss_output.items():
            print(f"  {k}: {v}")
    elif isinstance(loss_output, list):
        print("输出是列表，长度:", len(loss_output))
        for i, item in enumerate(loss_output):
            print(f"  项目{i}: 类型={type(item)}")
            if isinstance(item, dict):
                print(f"    字典键值: {item.keys()}")
    else:
        print(f"未知输出类型: {loss_output}")
    
    print("\n2. 测试评估模式:")
    model.eval()
    with torch.no_grad():
        pred_output = model(images)
    print(f"评估模式输出类型: {type(pred_output)}")
    print(f"输出长度: {len(pred_output)}")
    
    if isinstance(pred_output, list) and len(pred_output) > 0:
        print("第一个输出的键值:", pred_output[0].keys())
        for k, v in pred_output[0].items():
            print(f"  {k}: {v.shape if hasattr(v, 'shape') else v}")

if __name__ == "__main__":
    test_model_behavior()