# debug_detection_filter.py
"""调试检测过滤问题"""

import torch
from model.models.Multitask_model import CollaborativeMultiTaskModel
from utils.config_loader import get_config

def debug_detection_filter():
    print("🔍 调试检测过滤问题...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    configs = get_config(use_experiment_config=True, create_exp_dir=False)
    model_config = configs['model']
    
    # 创建模型
    model = CollaborativeMultiTaskModel(cfg=model_config)
    model.to(device)
    model.eval()
    
    # 模拟输入
    dummy_input = torch.randn(2, 3, 224, 224).to(device)
    
    print("🚀 进行模型推理...")
    with torch.no_grad():
        outputs = model(dummy_input, training_mode=False)
    
    if 'detections' not in outputs:
        print("❌ 没有detections输出")
        return
    
    detections = outputs['detections']
    print(f"📊 原始检测输出数量: {len(detections)}")
    
    # 方法1：检查过滤前的原始分数（修改后）
    print("\n🎯 方法1: 手动检查ROI Heads输出")
    _debug_roi_heads_output(model, dummy_input)
    
    # 方法2：临时修改阈值
    print("\n🎯 方法2: 测试不同置信度阈值")
    _test_different_thresholds(model, dummy_input)
    
    # 方法3：检查RPN输出
    print("\n🎯 方法3: 检查RPN提议框")
    _debug_rpn_output(model, dummy_input)
    
    # 方法4：直接调试内部状态
    _debug_detector_internal(model, dummy_input)

def _debug_roi_heads_output(model, input_tensor):
    """调试ROI Heads的原始输出 - 使用与方法2相同的调用路径"""
    try:
        # 获取检测头
        detector_head = model.detector_head
        
        # 临时保存原始阈值
        original_thresh = detector_head.roi_heads.score_thresh
        print(f"原始分数阈值: {original_thresh}")
        
        # 临时设置为0，查看所有检测
        detector_head.roi_heads.score_thresh = 0.0
        
        with torch.no_grad():
            # 关键修改：使用与方法2相同的调用路径
            # 通过model.forward()调用，而不是手动拼接流程
            
            # 1. 保存原始的training模式
            original_training = model.training
            
            # 2. 确保在eval模式（与方法2一致）
            model.eval()
            
            # 3. 使用方法2的调用方式
            outputs = model(input_tensor, training_mode=False)
            
            # 4. 检查detections
            if 'detections' not in outputs:
                print("❌ 没有detections输出")
                return
            
            detections = outputs['detections']
            
            # 5. 打印详细信息
            if isinstance(detections, list) and len(detections) > 0:
                total_detections = sum(len(det['boxes']) for det in detections)
                print(f"阈值=0时的检测数量: {total_detections}")
                
                if total_detections > 0:
                    # 检查分数分布
                    all_scores = torch.cat([det['scores'] for det in detections])
                    print(f"分数统计:")
                    print(f"  最小值: {all_scores.min().item():.4f}")
                    print(f"  最大值: {all_scores.max().item():.4f}") 
                    print(f"  平均值: {all_scores.mean().item():.4f}")
                    print(f"  中位数: {all_scores.median().item():.4f}")
                    
                    # 检查框坐标
                    all_boxes = torch.cat([det['boxes'] for det in detections])
                    print(f"边界框坐标范围:")
                    print(f"  x1: [{all_boxes[:, 0].min().item():.1f}, {all_boxes[:, 0].max().item():.1f}]")
                    print(f"  y1: [{all_boxes[:, 1].min().item():.1f}, {all_boxes[:, 1].max().item():.1f}]")
                    print(f"  x2: [{all_boxes[:, 2].min().item():.1f}, {all_boxes[:, 2].max().item():.1f}]")
                    print(f"  y2: [{all_boxes[:, 3].min().item():.1f}, {all_boxes[:, 3].max().item():.1f}]")
                    
                    # 检查不同阈值的数量
                    thresholds = [0.001, 0.01, 0.05, 0.1, 0.3, 0.5]
                    print(f"不同阈值的检测数量:")
                    for thresh in thresholds:
                        count = sum([(det['scores'] > thresh).sum().item() for det in detections])
                        print(f"  阈值 {thresh}: {count} 个检测")
            else:
                print("❌ detections列表为空")
            
            # 6. 恢复原始training模式
            if original_training:
                model.train()
        
        # 恢复原始阈值
        detector_head.roi_heads.score_thresh = original_thresh
        
    except Exception as e:
        print(f"❌ 调试ROI Heads时出错: {e}")
        import traceback
        traceback.print_exc()

def _debug_detector_internal(model, input_tensor):
    """直接调试检测头内部状态"""
    try:
        print("\n🎯 方法4: 直接调试检测头内部状态")
        
        # 获取特征
        with torch.no_grad():
            encoder_features = model.backbone(input_tensor)
            detector_features = model.detector_adapter(encoder_features)
            
            print(f"检测特征图信息:")
            for name, feat in detector_features.items():
                print(f"  {name}: shape={feat.shape}")
            
            # 检查第一个特征图的stride
            first_feature_name = next(iter(detector_features.keys()))
            first_feature = detector_features[first_feature_name]
            h, w = first_feature.shape[-2:]
            
            # 估计图像尺寸（使用Multitask_model.py的逻辑）
            if 'c2' in first_feature_name:
                stride = 8
            elif 'c3' in first_feature_name:
                stride = 16
            elif 'c4' in first_feature_name:
                stride = 32
            else:
                stride = 8  # 默认
            
            estimated_size = (h * stride, w * stride)
            print(f"使用的stride: {stride}")
            print(f"估计的图像尺寸: {estimated_size}")
            print(f"实际输入尺寸: {input_tensor.shape[-2:]}")
            
    except Exception as e:
        print(f"❌ 调试内部状态时出错: {e}")

def _test_different_thresholds(model, input_tensor):
    """测试不同置信度阈值"""
    try:
        detector_head = model.detector_head
        original_thresh = detector_head.roi_heads.score_thresh
        
        thresholds = [0.0, 0.001, 0.01, 0.05, 0.1]
        
        for thresh in thresholds:
            detector_head.roi_heads.score_thresh = thresh
            
            with torch.no_grad():
                outputs = model(input_tensor, training_mode=False)
                detections = outputs['detections']
                total_detections = sum(len(det['boxes']) for det in detections)
                print(f"阈值 {thresh}: {total_detections} 个检测")
        
        # 恢复原始阈值
        detector_head.roi_heads.score_thresh = original_thresh
        
    except Exception as e:
        print(f"❌ 测试阈值时出错: {e}")

def _debug_rpn_output(model, input_tensor):
    """调试RPN输出"""
    try:
        encoder_features = model.backbone(input_tensor)
        detector_features = model.detector_adapter(encoder_features)
        
        first_feature = next(iter(detector_features.values()))
        h, w = first_feature.shape[-2:]
        estimated_image_size = (h * 32, w * 32)
        image_sizes = [estimated_image_size] * input_tensor.shape[0]
        
        from torchvision.models.detection.image_list import ImageList
        dummy_images = torch.randn(input_tensor.shape[0], 3, *estimated_image_size, 
                                 device=input_tensor.device)
        images = ImageList(dummy_images, image_sizes)
        
        # RPN前向
        rpn_output = model.detector_head.rpn(images, detector_features)
        
        if isinstance(rpn_output, tuple):
            proposals, _ = rpn_output
            total_proposals = sum(len(prop) for prop in proposals)
            print(f"RPN生成的提议框总数: {total_proposals}")
            
            if total_proposals > 0:
                # 检查提议框质量
                for i, prop in enumerate(proposals):
                    if len(prop) > 0:
                        print(f"  图像{i}的提议框示例: {prop[0]}")  # 第一个提议框
                        break
        else:
            print("❌ RPN没有生成提议框")
            
    except Exception as e:
        print(f"❌ 调试RPN时出错: {e}")

if __name__ == '__main__':
    debug_detection_filter()