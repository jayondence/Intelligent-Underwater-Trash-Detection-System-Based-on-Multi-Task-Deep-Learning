import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import os
from sklearn.metrics import average_precision_score
import warnings
warnings.filterwarnings('ignore')


class AverageMeter:
    """计算并存储平均值"""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def save_loss_plot(train_losses, val_losses, val_mAP_scores, save_path="loss_plot.png"):
    """保存损失曲线图"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 总损失
    ax1 = axes[0, 0]
    if 'total' in train_losses:
        ax1.plot(train_losses['total'], label='Train loss', color='blue', marker='o')
    if 'total' in val_losses:
        ax1.plot(val_losses['total'], label='Val loss', color='red', marker='s')
    else:
        # 如果没有验证损失，只显示训练损失
        pass
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Total Loss Curve')
    ax1.legend()
    ax1.grid(True)
    
    # 各个损失分量（训练）
    ax2 = axes[0, 1]
    colors = ['blue', 'red', 'green', 'orange', 'purple']
    loss_keys = ['classifier', 'box_reg', 'objectness', 'rpn_box_reg']
    for i, (key, color) in enumerate(zip(loss_keys, colors)):
        if key in train_losses:
            ax2.plot(train_losses[key], label=f'Train {key}', color=color, linestyle='-', marker='o')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.set_title('Training Loss Components')
    ax2.legend()
    ax2.grid(True)
    
    # mAP曲线
    ax3 = axes[1, 0]
    if val_mAP_scores:
        ax3.plot(val_mAP_scores, label='Validation mAP', color='green', marker='s')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('mAP')
        ax3.set_title('Validation mAP Curve')
        ax3.legend()
        ax3.grid(True)
    
    # 训练损失条形图
    ax4 = axes[1, 1]
    if 'total' in train_losses:
        epochs = range(1, len(train_losses['total']) + 1)
        ax4.bar(epochs, train_losses['total'], alpha=0.7, color='blue')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Train Loss')
        ax4.set_title('Training Loss Bar Chart')
        ax4.grid(True, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"损失曲线已保存到: {save_path}")


def compute_iou(box1, box2):
    """计算两个边界框的IoU"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    # 计算交集面积
    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    
    # 计算并集面积
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - inter_area
    
    # 计算IoU
    iou = inter_area / union_area if union_area > 0 else 0
    
    return iou


def compute_ap(predictions, targets, iou_threshold=0.5):
    """计算单个类别的平均精度"""
    if len(predictions) == 0:
        return 0
    
    # 获取预测的置信度和匹配标志
    scores = []
    matches = []
    
    for pred_box, pred_score in zip(predictions['boxes'], predictions['scores']):
        # 检查是否与任何真实框匹配
        matched = False
        for target_box in targets['boxes']:
            iou = compute_iou(pred_box, target_box)
            if iou >= iou_threshold:
                matched = True
                break
        
        scores.append(pred_score)
        matches.append(matched)
    
    # 如果没有匹配，返回0
    if not any(matches):
        return 0
    
    # 计算平均精度
    scores = np.array(scores)
    matches = np.array(matches, dtype=int)
    
    # 按置信度排序
    sorted_indices = np.argsort(-scores)
    scores = scores[sorted_indices]
    matches = matches[sorted_indices]
    
    # 计算精度和召回率
    tp_cumsum = np.cumsum(matches)
    fp_cumsum = np.cumsum(1 - matches)
    
    precision = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-10)
    recall = tp_cumsum / (len(targets['boxes']) + 1e-10)
    
    # 计算AP（使用11点插值法）
    ap = 0
    for t in np.arange(0, 1.1, 0.1):
        mask = recall >= t
        if mask.any():
            p = np.max(precision[mask])
        else:
            p = 0
        ap += p / 11
    
    return ap


def compute_mAP(predictions_list, targets_list, class_names, iou_threshold=0.5):
    """计算所有类别的mAP"""
    num_classes = len(class_names)
    
    if num_classes == 0 or len(predictions_list) == 0:
        return 0.0, np.zeros(num_classes)
    
    # 初始化每个类别的统计
    tp_fp_lists = [[] for _ in range(num_classes)]  # 每个预测是TP还是FP
    scores_lists = [[] for _ in range(num_classes)]  # 预测的置信度
    gt_counts = [0 for _ in range(num_classes)]      # 每个类别的真实标注数量
    
    # 为每个样本计算匹配
    for pred_dict, target_dict in zip(predictions_list, targets_list):
        pred_boxes = pred_dict['boxes']
        pred_scores = pred_dict['scores']
        pred_labels = pred_dict['labels']
        gt_boxes = target_dict['boxes']
        gt_labels = target_dict['labels']
        
        # 统计真实标注数量
        for label in gt_labels:
            if 0 <= label < num_classes:
                gt_counts[label] += 1
        
        # 为每个预测找到最佳匹配
        for pred_box, pred_score, pred_label in zip(pred_boxes, pred_scores, pred_labels):
            if pred_label >= num_classes or pred_label < 0:
                continue  # 跳过无效的标签
            
            best_iou = 0
            best_gt_idx = -1
            
            # 寻找相同类别中IoU最大的真实框
            for i, (gt_box, gt_label) in enumerate(zip(gt_boxes, gt_labels)):
                if gt_label == pred_label:
                    iou = compute_iou(pred_box, gt_box)
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = i
            
            # 判断是TP还是FP
            if best_iou >= iou_threshold:
                # 这是TP
                tp_fp_lists[pred_label].append(1)  # 1表示TP
                scores_lists[pred_label].append(pred_score)
                # 标记这个真实框已被匹配（简化处理）
            else:
                # 这是FP
                tp_fp_lists[pred_label].append(0)  # 0表示FP
                scores_lists[pred_label].append(pred_score)
    
    # 计算每个类别的AP
    ap_per_class = np.zeros(num_classes)
    
    for c in range(num_classes):
        if len(tp_fp_lists[c]) == 0 or gt_counts[c] == 0:
            ap_per_class[c] = 0
            continue
        
        # 按置信度排序
        sorted_indices = np.argsort(-np.array(scores_lists[c]))
        tp_fp = np.array(tp_fp_lists[c])[sorted_indices]
        
        # 计算精度和召回率
        tp_cumsum = np.cumsum(tp_fp)
        fp_cumsum = np.cumsum(1 - tp_fp)
        
        precision = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-10)
        recall = tp_cumsum / (gt_counts[c] + 1e-10)
        
        # 计算AP（使用11点插值法）
        ap = 0
        for t in np.arange(0, 1.1, 0.1):
            mask = recall >= t
            if mask.any():
                p = np.max(precision[mask])
            else:
                p = 0
            ap += p / 11
        
        ap_per_class[c] = ap
    
    # 计算mAP（跳过背景类）
    valid_classes = ap_per_class[1:]  # 跳过背景类
    if len(valid_classes) > 0:
        mAP = np.mean(valid_classes[valid_classes > 0])
    else:
        mAP = 0.0
    
    return mAP, ap_per_class


def visualize_detection(image, boxes, scores, labels, class_names, class_colors, 
                       save_path=None, show=True, confidence_threshold=0.3):
    """可视化检测结果"""
    fig, ax = plt.subplots(1, figsize=(15, 10))
    
    # 显示图片
    ax.imshow(image)
    
    # 绘制边界框
    for box, score, label in zip(boxes, scores, labels):
        if score < confidence_threshold:
            continue
            
        x1, y1, x2, y2 = box
        width = x2 - x1
        height = y2 - y1
        
        # 确保标签在有效范围内
        if label >= len(class_names):
            continue
            
        class_name = class_names[label]
        color = class_colors[label] if label < len(class_colors) else (255, 0, 0)
        
        # 转换为RGB元组
        if isinstance(color, tuple):
            color_rgb = tuple(c/255 for c in color)
        else:
            color_rgb = (1, 0, 0)  # 默认为红色
        
        # 创建矩形框
        rect = patches.Rectangle(
            (x1, y1), width, height,
            linewidth=2, edgecolor=color_rgb, facecolor='none'
        )
        ax.add_patch(rect)
        
        # 添加标签文本
        text = f"{class_name}: {score:.2f}"
        ax.text(
            x1, y1 - 10, text,
            bbox=dict(facecolor=color_rgb, alpha=0.7, boxstyle='round,pad=0.2'),
            fontsize=10, color='white', fontweight='bold'
        )
    
    ax.axis('off')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"可视化结果已保存到: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


# utils.py 中的 visualize_predictions 函数修改

def visualize_predictions(image_path, pred_boxes, pred_scores, pred_labels,
                         gt_boxes=None, gt_labels=None, class_names=None, 
                         class_colors=None):
    """可视化预测结果和真实标注"""
    # 加载图片
    image = Image.open(image_path).convert("RGB")
    
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    
    # 显示预测结果
    ax1 = axes[0]
    ax1.imshow(image)
    ax1.set_title('Prediction result', fontsize=16, fontweight='bold')
    
    # 绘制预测框
    for box, score, label in zip(pred_boxes, pred_scores, pred_labels):
        x1, y1, x2, y2 = box
        width = x2 - x1
        height = y2 - y1
        
        if label < len(class_names):
            class_name = class_names[label]
            if class_colors and label < len(class_colors):
                color = class_colors[label]
                # 确保颜色值在0-1范围内（如果原本是0-255）
                if isinstance(color, tuple) and len(color) == 3:
                    if all(c > 1 for c in color):
                        color = tuple(c/255 for c in color)
            else:
                color = 'red'  # 默认颜色
        else:
            class_name = f"未知 {label}"
            color = 'gray'
        
        rect = patches.Rectangle(
            (x1, y1), width, height,
            linewidth=2, edgecolor=color, facecolor='none'
        )
        ax1.add_patch(rect)
        
        text = f"{class_name}: {score:.2f}"
        ax1.text(x1, y1 - 10, text, bbox=dict(facecolor=color, alpha=0.5),
                fontsize=8, color='white')
    
    ax1.axis('off')
    
    # 显示真实标注
    ax2 = axes[1]
    ax2.imshow(image)
    ax2.set_title('True annotation', fontsize=16, fontweight='bold')
    
    if gt_boxes is not None and gt_labels is not None:
        for box, label in zip(gt_boxes, gt_labels):
            x1, y1, x2, y2 = box
            width = x2 - x1
            height = y2 - y1
            
            if label < len(class_names):
                class_name = class_names[label]
                if class_colors and label < len(class_colors):
                    color = class_colors[label]
                    # 确保颜色值在0-1范围内
                    if isinstance(color, tuple) and len(color) == 3:
                        if all(c > 1 for c in color):
                            color = tuple(c/255 for c in color)
                else:
                    color = 'green'
            else:
                class_name = f"未知 {label}"
                color = 'gray'
            
            rect = patches.Rectangle(
                (x1, y1), width, height,
                linewidth=2, edgecolor=color, facecolor='none', linestyle='--'
            )
            ax2.add_patch(rect)
            
            text = f"{class_name}"
            ax2.text(x1, y1 - 10, text, bbox=dict(facecolor=color, alpha=0.5),
                    fontsize=8, color='white')
    
    ax2.axis('off')
    
    plt.tight_layout()
    plt.show()