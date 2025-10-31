"""优化的检测评估脚本：兼容训练逻辑，保证评估合理性"""

import torch
import numpy as np
import json
import argparse
import yaml
import sys
from pathlib import Path
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import cv2

from models.multitask_model import MultiTaskModel
from data.multitask_dataset import MultiTaskDataset, multitask_collate

def create_eval_dataset(cfg, use_real_data=True, num_samples=50):
    """创建评估数据集（支持真实数据和伪数据）"""
    dcfg = cfg.get('dataset', {})
    input_size = tuple(dcfg.get('input_size', [640, 640]))
    classes = cfg.get('classes', ['animal_crab', 'animal_fish', 'trash_bottle', 'trash_can'])
    
    if use_real_data and 'val_path' in dcfg and dcfg['val_path']:
        val_json = dcfg['val_path']
        val_root = dcfg.get('val_images_root') or dcfg.get('images_root', '')
        
        if Path(val_json).exists() and Path(val_root).exists():
            print(f"使用真实验证集进行评估: {val_json}")
            val_annotations, classes_from_json = build_annotations_from_coco(val_json)
            classes = cfg.get('classes') or classes_from_json or classes
            
            dataset = MultiTaskDataset(
                annotations=val_annotations, img_root=val_root, input_size=input_size,
                classes=classes, aug=False, enh_mode=cfg.get('enhancement', {}).get('mode', 'hist_eq')
            )
            print(f"真实验证集加载成功: {len(dataset)} 个样本")
            return dataset, classes
        

def build_annotations_from_coco(json_path):
    """从COCO格式构建标注（与训练脚本保持一致）"""
    with open(json_path, 'r', encoding='utf-8') as f:
        coco = json.load(f)
        id_to_name = {c['id']: c.get('name', str(c['id'])) for c in coco.get('categories', [])}
        classes = [c.get('name', str(c['id'])) for c in coco.get('categories', [])]
        img_items = {}
        for img in coco.get('images', []):
            file_name = img.get('file_name')
            img_items[img['id']] = {'image_path': file_name, 'annotations': []}
        for ann in coco.get('annotations', []):
            img_id = ann['image_id']
            if img_id not in img_items: 
                continue
            bbox = ann['bbox']  # [x, y, w, h] in pixels
            cat_name = id_to_name.get(ann['category_id'], 'other')
            img_items[img_id]['annotations'].append({
                'bbox': bbox, 'category': cat_name, 'format': 'coco'
            })
        return list(img_items.values()), classes

def iou(boxA, boxB):
    """计算两个边界框的IoU"""
    xa1, ya1, xa2, ya2 = boxA
    xb1, yb1, xb2, yb2 = boxB
    x1 = max(xa1, xb1)
    y1 = max(ya1, yb1)
    x2 = min(xa2, xb2)
    y2 = min(ya2, yb2)
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    areaA = max(0.0, xa2 - xa1) * max(0.0, ya2 - ya1)
    areaB = max(0.0, xb2 - xb1) * max(0.0, yb2 - yb1)
    union = areaA + areaB - inter
    return inter / union if union != 0 else 0.0


def simple_nms(heatmap, kernel_size=3):
    """简单的非极大值抑制"""
    pad = (kernel_size - 1) // 2
    hmax = torch.nn.functional.max_pool2d(
        heatmap, (kernel_size, kernel_size), stride=1, padding=pad)
    keep = (hmax == heatmap).float()
    return heatmap * keep


def extract_predictions_compatible(obj_logits, box_reg, detection_cfg):
    """
    兼容训练逻辑的预测提取
    参数通过配置传入
    """
    batch_size = obj_logits.shape[0]
    pred_boxes_list = []
    pred_scores_list = []
    
    # 从配置获取参数
    heatmap_threshold = detection_cfg.get('heatmap_threshold', 0.1)
    nms_threshold = detection_cfg.get('nms_threshold', 0.3)
    use_regression = detection_cfg.get('use_regression', False)
    regression_weight = detection_cfg.get('regression_weight', 0.3)
    fixed_box_size = detection_cfg.get('fixed_box_size', 0.1)
    max_predictions = detection_cfg.get('max_predictions_per_image', 100)
    
    # 应用sigmoid获取热图
    heatmap = torch.sigmoid(obj_logits)
    
    for b in range(batch_size):
        batch_heatmap = heatmap[b, 0]  # [H, W]
        
        # 应用NMS去除重复检测
        if nms_threshold > 0:
            nms_heatmap = simple_nms(batch_heatmap.unsqueeze(0).unsqueeze(0))[0, 0]
        else:
            nms_heatmap = batch_heatmap
        
        # 找到热图中的局部极大值点
        H, W = nms_heatmap.shape
        pred_mask = nms_heatmap > heatmap_threshold
        pred_indices = torch.nonzero(pred_mask, as_tuple=False)
        
        boxes = []
        scores = []
        
        for idx in pred_indices:
            y, x = idx[0].item(), idx[1].item()
            confidence = nms_heatmap[y, x].item()
            
            # 基于热图位置生成边界框
            cx = x / W
            cy = y / H
            
            # 使用固定大小的框作为基础
            box_size = fixed_box_size
            x1 = max(0.0, cx - box_size/2)
            y1 = max(0.0, cy - box_size/2)
            x2 = min(1.0, cx + box_size/2)
            y2 = min(1.0, cy + box_size/2)
            
            # 如果启用回归且回归头可用
            if use_regression and box_reg is not None:
                try:
                    dx, dy, dw, dh = box_reg[b, :, y, x].cpu().numpy()
                    # 使用回归结果调整框位置和大小
                    reg_cx = (x + dx * regression_weight) / W
                    reg_cy = (y + dy * regression_weight) / H
                    reg_w = max(0.05, min(0.3, box_size + dw * regression_weight))
                    reg_h = max(0.05, min(0.3, box_size + dh * regression_weight))
                    
                    x1 = max(0.0, reg_cx - reg_w/2)
                    y1 = max(0.0, reg_cy - reg_h/2)
                    x2 = min(1.0, reg_cx + reg_w/2)
                    y2 = min(1.0, reg_cy + reg_h/2)
                except:
                    pass  # 回归失败时使用固定框
            
            boxes.append([x1, y1, x2, y2])
            scores.append(confidence)
        
        # 按置信度排序并限制数量
        if len(scores) > 0:
            sorted_indices = np.argsort(scores)[::-1]
            if max_predictions > 0:
                sorted_indices = sorted_indices[:max_predictions]
            boxes = np.array(boxes)[sorted_indices]
            scores = np.array(scores)[sorted_indices]
        else:
            boxes = np.array([])
            scores = np.array([])
        
        pred_boxes_list.append(boxes)
        pred_scores_list.append(scores)
    
    return pred_boxes_list, pred_scores_list


def compute_detection_metrics_simple(all_gts, all_preds, eval_cfg):
    """
    简化的检测指标计算
    参数通过配置传入
    """
    iou_threshold = eval_cfg.get('iou_threshold', 0.3)
    
    tp, fp, total_gt = 0, 0, 0
    matched_pairs = []
    
    for i, (gts, (preds, scores)) in enumerate(zip(all_gts, all_preds)):
        total_gt += len(gts)
        gt_matched = np.zeros(len(gts), dtype=bool)
        
        # 按置信度排序预测
        if len(preds) > 0:
            sorted_indices = np.argsort(scores)[::-1]
            sorted_preds = preds[sorted_indices]
            
            for pred_idx, pred_box in enumerate(sorted_preds):
                best_iou = 0.0
                best_gt_idx = -1
                
                for gt_idx, gt_box in enumerate(gts):
                    if not gt_matched[gt_idx]:
                        iou_val = iou(pred_box, gt_box)
                        if iou_val > best_iou:
                            best_iou = iou_val
                            best_gt_idx = gt_idx
                
                if best_iou >= iou_threshold and best_gt_idx != -1:
                    tp += 1
                    gt_matched[best_gt_idx] = True
                    matched_pairs.append((i, best_gt_idx, pred_idx, best_iou))
                else:
                    fp += 1
        else:
            # 没有预测，所有GT都是漏检
            pass
    
    fn = total_gt - tp  # 漏检数
    
    # 计算指标（带保护）
    precision = tp / (tp + fp + 1e-10)
    recall = tp / (total_gt + 1e-10)
    f1 = 2 * precision * recall / (precision + recall + 1e-10)
    
    # 简化的AP计算（单点近似）
    ap = precision * recall  # 简化版本
    
    return {
        'precision': float(precision),
        'recall': float(recall), 
        'f1_score': float(f1),
        'AP': float(ap),
        'TP': int(tp),
        'FP': int(fp),
        'FN': int(fn),
        'total_GT': int(total_gt),
        'matched_pairs': len(matched_pairs)
    }


def visualize_detections(image, pred_boxes, gt_boxes, save_path):
    """可视化检测结果用于调试"""
    if isinstance(image, torch.Tensor):
        image = image.cpu().numpy().transpose(1, 2, 0)
        image = (image * 255).astype(np.uint8)
    
    # 创建副本
    vis_img = image.copy()
    H, W = vis_img.shape[:2]
    
    # 绘制预测框（红色）
    for box in pred_boxes:
        x1, y1, x2, y2 = box
        x1, x2 = int(x1 * W), int(x2 * W)
        y1, y2 = int(y1 * H), int(y2 * H)
        cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 0, 255), 2)
    
    # 绘制真实框（绿色）
    for box in gt_boxes:
        x1, y1, x2, y2 = box
        x1, x2 = int(x1 * W), int(x2 * W)
        y1, y2 = int(y1 * H), int(y2 * H)
        cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    cv2.imwrite(str(save_path), vis_img)


def evaluate_detection_simple(model, dataloader, device, output_dir, eval_cfg):
    """
    简化的检测评估
    参数通过配置传入
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # 从配置获取参数
    num_visualize = eval_cfg.get('num_visualize', 5)
    max_batches = eval_cfg.get('max_batches', 50)
    batch_size = eval_cfg.get('batch_size', 2)
    detection_cfg = eval_cfg.get('detection', {})
    
    model.eval()
    all_gts = []
    all_preds = []
    visualization_count = 0
    
    print("开始检测评估...")
    print(f"评估配置: {eval_cfg}")
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            # 适配数据格式
            if len(batch) == 3:
                img_tensor, det_target, _ = batch
            elif len(batch) == 2:
                img_tensor, targets = batch
                det_target = targets
            else:
                continue
            
            img = img_tensor.to(device)
            outputs = model(img, training_mode=False)
            
            # 提取预测
            if 'obj_logits' in outputs and 'box_reg' in outputs:
                obj_logits = outputs['obj_logits']
                box_reg = outputs['box_reg']
                
                # 使用兼容的预测提取方法
                pred_boxes_list, pred_scores_list = extract_predictions_compatible(
                    obj_logits, box_reg, detection_cfg
                )
            else:
                print(f"跳过批次 {batch_idx}: 无检测输出")
                continue
            
            # 处理每个样本
            for b in range(img.shape[0]):
                # 获取真实标注
                gt_boxes = np.array([])
                if b < len(det_target) and 'boxes' in det_target[b]:
                    gt_data = det_target[b]['boxes']
                    if isinstance(gt_data, torch.Tensor):
                        gt_boxes = gt_data.cpu().numpy()
                    elif isinstance(gt_data, (list, np.ndarray)):
                        gt_boxes = np.array(gt_data)
                    else:
                        gt_boxes = np.array([])
                
                # 确保gt_boxes是二维数组
                if gt_boxes.ndim == 1 and len(gt_boxes) == 4:
                    gt_boxes = gt_boxes.reshape(1, -1)
                elif gt_boxes.ndim == 1:
                    gt_boxes = np.array([])
                
                # 获取预测
                if b < len(pred_boxes_list):
                    pred_boxes = pred_boxes_list[b]
                    pred_scores = pred_scores_list[b]
                else:
                    pred_boxes = np.array([])
                    pred_scores = np.array([])
                
                # 确保pred_boxes是二维数组
                if pred_boxes.ndim == 1 and len(pred_boxes) == 4:
                    pred_boxes = pred_boxes.reshape(1, -1)
                elif pred_boxes.ndim == 1:
                    pred_boxes = np.array([])
                
                all_gts.append(gt_boxes)
                all_preds.append((pred_boxes, pred_scores))
                
                # 可视化样本用于调试
                if visualization_count < num_visualize and len(gt_boxes) > 0:
                    vis_path = output_dir / f"detection_vis_{visualization_count}.png"
                    visualize_detections(img_tensor[b], pred_boxes, gt_boxes, vis_path)
                    visualization_count += 1
                    print(f"可视化样本保存到: {vis_path}")
            
            if batch_idx % 10 == 0:
                print(f"处理批次 {batch_idx}/{len(dataloader)}")
                
            # 限制评估样本数量，保证速度
            if batch_idx >= max_batches:
                print(f"达到评估批次数量限制: {max_batches}")
                break
    
    print(f"评估完成: {len(all_gts)} 个样本")
    
    # 计算指标
    metrics = compute_detection_metrics_simple(all_gts, all_preds, eval_cfg)
    
    # 输出详细统计
    total_preds = sum(len(preds) for preds, _ in all_preds)
    total_gts = sum(len(gts) for gts in all_gts)
    print(f"总预测框数: {total_preds}")
    print(f"总真实框数: {total_gts}")
    print(f"平均每图预测框: {total_preds/len(all_gts):.2f}" if len(all_gts) > 0 else 0)
    
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/data.yaml')
    parser.add_argument('--model_cfg', type=str, default='configs/model.yaml')
    parser.add_argument('--eval_cfg', type=str, default='configs/detect_eval.yaml')  # 新增评估配置
    parser.add_argument('--model_ckpt', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='pics/visualization')
    parser.add_argument('--use_real_data', action='store_true')
    parser.add_argument('--num_samples', type=int, default=50)
    args = parser.parse_args()
    
    if not Path(args.model_ckpt).exists():
        print(f"错误: 模型文件不存在: {args.model_ckpt}")
        sys.exit(1)
    
    # 读取所有配置
    cfg = yaml.safe_load(Path(args.config).read_text())
    model_cfg = yaml.safe_load(Path(args.model_cfg).read_text())
    
    # 读取评估配置（如果文件存在）
    if Path(args.eval_cfg).exists():
        eval_cfg = yaml.safe_load(Path(args.eval_cfg).read_text())
    else:
        # 使用默认配置
        eval_cfg = {
            'detection': {
                'heatmap_threshold': 0.3,  # 提高阈值减少FP
                'nms_threshold': 0.5,
                'use_regression': True,
                'regression_weight': 0.3,
                'fixed_box_size': 0.1,
                'max_predictions_per_image': 100
            },
            'evaluation': {
                'iou_threshold': 0.3,
                'num_visualize': 5,
                'max_batches': 50,
                'batch_size': 2
            }
        }
        print(f"评估配置文件不存在: {args.eval_cfg}，使用默认配置")
    
    # 合并评估配置
    final_eval_cfg = {**eval_cfg.get('evaluation', {}), 'detection': eval_cfg.get('detection', {})}
    
    # 创建数据集
    dataset, classes = create_eval_dataset(cfg, args.use_real_data, args.num_samples)
    dataloader = DataLoader(
        dataset, 
        batch_size=final_eval_cfg.get('batch_size', 2), 
        shuffle=False, 
        collate_fn=multitask_collate
    )
    
    # 设备设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MultiTaskModel(cfg=model_cfg)
    model.to(device)

    # 加载权重（宽松模式）
    ckpt = torch.load(args.model_ckpt, map_location=device)
    if 'model_state' in ckpt:
        model_state = ckpt['model_state']
    else:
        model_state = ckpt
    
    try:
        model.load_state_dict(model_state, strict=False)
        print("模型权重加载成功（宽松模式）")
    except Exception as e:
        print(f"权重加载失败: {e}")
        return
    
    # 执行评估
    results = evaluate_detection_simple(
        model, dataloader, device, 
        args.output_dir, 
        final_eval_cfg
    )
    
    # 输出结果
    print('\n=== 检测评估结果 (配置化版本) ===')
    for key, value in results.items():
        if isinstance(value, float):
            print(f'{key}: {value:.4f}')
        else:
            print(f'{key}: {value}')
    
    # 保存结果和配置
    output_dir = Path(args.output_dir)
    result_file = output_dir / 'detection_evaluation.json'
    with open(result_file, 'w') as f:
        json.dump({
            'results': results,
            'eval_config': final_eval_cfg
        }, f, indent=2)
    print(f"评估结果已保存到: {result_file}")


if __name__ == '__main__':
    main()
    