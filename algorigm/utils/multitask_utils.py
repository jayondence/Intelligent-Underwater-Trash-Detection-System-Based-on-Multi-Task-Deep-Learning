import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import os
from sklearn.metrics import average_precision_score
from configs.detection_config import Config 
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

def save_multi_task_loss_plot(train_losses, val_mAP_scores, 
                             learning_rate_history=None,
                             enhancement_weights=None,
                             save_path="multi_task_loss_plot.png"):
    """
    保存多任务模型的损失曲线图 - 2x3布局
    """
    fig, axes = plt.subplots(2, 3, figsize=(22, 14))  # 2行3列，加大尺寸避免拥挤
    val_mAP_scores = [score for score in val_mAP_scores if np.isnan(score) == False and score is not None]
    
    # 确保train_losses是字典
    if not isinstance(train_losses, dict):
        train_losses = dict(train_losses)
    
    # ===================== 第一行 =====================
    
    # 1. 总损失曲线 (0,0) - 区分训练阶段
    ax1 = axes[0, 0]
    if 'total' in train_losses and train_losses['total']:
        epochs = range(1, len(train_losses['total']) + 1)
        
        # 绘制总损失（黑色实线）
        line_total, = ax1.plot(epochs, train_losses['total'], 
                              label='Total Loss', color='black', 
                              linewidth=3, marker='o', markersize=6)
        
        # 区分训练阶段
        detector_only_epochs = getattr(Config, 'DETECTOR_ONLY_EPOCHS', 4)
        total_epochs = len(epochs)
        
        if Config.FREEZE_ENHANCEMENT_AT_START and total_epochs > detector_only_epochs:
            # 检测专用阶段背景色
            ax1.axvspan(0.5, detector_only_epochs + 0.5, alpha=0.2, color='lightblue',
                       label=f'Detector-Only (Epochs 1-{detector_only_epochs})')
            
            # 联合训练阶段背景色
            ax1.axvspan(detector_only_epochs + 0.5, total_epochs + 0.5, alpha=0.2, color='lightgreen',
                       label=f'Joint Training (Epochs {detector_only_epochs+1}-{total_epochs})')
            
            # 添加阶段分隔线
            ax1.axvline(x=detector_only_epochs + 0.5, color='gray', linestyle='--', 
                       linewidth=1, alpha=0.5)
            
            # 阶段标注
            ax1.text(detector_only_epochs + 0.5, ax1.get_ylim()[1] * 0.95, 
                    'Phase Change', rotation=90, verticalalignment='top',
                    horizontalalignment='right', fontsize=9, color='gray')
        else:
            # 没有分阶段，全部是联合训练
            ax1.axvspan(0.5, total_epochs + 0.5, alpha=0.2, color='lightgreen',
                       label='Joint Training')
        
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Total Loss', fontsize=12)
        ax1.set_title('Total Loss with Training Phases', fontsize=14, fontweight='bold')
        ax1.legend(loc='upper right', fontsize=9)
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim(0.5, total_epochs + 0.5)
        
        # 添加数值标注
        if len(epochs) > 0:
            initial_loss = train_losses['total'][0]
            final_loss = train_losses['total'][-1]
            improvement = (initial_loss - final_loss) / initial_loss * 100 if initial_loss > 0 else 0
            
            info_text = f"Initial: {initial_loss:.4f}\nFinal: {final_loss:.4f}\n"
            info_text += f"Improvement: {improvement:.1f}%"
            
            ax1.text(0.02, 0.98, info_text, transform=ax1.transAxes,
                    verticalalignment='top', fontsize=9,
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    else:
        ax1.text(0.5, 0.5, 'No total loss data', 
                ha='center', va='center', transform=ax1.transAxes, fontsize=12)
        ax1.set_title('Total Loss with Training Phases', fontsize=14, fontweight='bold')
        ax1.axis('off')
    
    # 2. 检测与增强损失对比 (0,1) - 修改：不记录独立检测阶段的增强损失
    ax2 = axes[0, 1]
    if 'detection' in train_losses and 'enhancement' in train_losses:
        if train_losses['detection'] and train_losses['enhancement']:
            # 获取配置参数
            detector_only_epochs = getattr(Config, 'DETECTOR_ONLY_EPOCHS', 4)
            freeze_at_start = getattr(Config, 'FREEZE_ENHANCEMENT_AT_START', True)
            
            # 准备数据 - 修改：独立检测阶段不记录增强损失
            epochs = range(1, len(train_losses['detection']) + 1)
            detection_losses = train_losses['detection']
            enhancement_losses = train_losses['enhancement']
            
            # 创建双Y轴
            ax2_det = ax2
            ax2_enh = ax2.twinx()
            
            # 检测损失（左轴）- 始终显示
            color_det = 'blue'
            line_det, = ax2_det.plot(epochs, detection_losses, 
                                    label='Detection Loss', color=color_det, 
                                    linewidth=2, marker='o', markersize=5)
            ax2_det.set_xlabel('Epoch', fontsize=12)
            ax2_det.set_ylabel('Detection Loss', color=color_det, fontsize=12)
            ax2_det.tick_params(axis='y', labelcolor=color_det)
            
            # 增强损失（右轴）- 只显示联合训练阶段
            color_enh = 'red'
            
            if freeze_at_start and len(epochs) > detector_only_epochs:
                # 只绘制联合训练阶段的增强损失
                joint_epochs = range(detector_only_epochs + 1, len(epochs) + 1)
                joint_enh_losses = enhancement_losses[detector_only_epochs:]  # 从联合训练阶段开始
                
                line_enh, = ax2_enh.plot(joint_epochs, joint_enh_losses, 
                                        label='Enhancement Loss (Joint only)', color=color_enh, 
                                        linewidth=2, marker='s', markersize=5, linestyle='--')
                
                # 标记独立检测阶段（增强损失为0或冻结）
                ax2.axvspan(0.5, detector_only_epochs + 0.5, alpha=0.2, color='lightgray',
                           label='Enhancement Frozen')
                
                # 添加阶段标注
                ax2.text(detector_only_epochs/2, ax2_enh.get_ylim()[1] * 0.9, 
                        'Enhancement\nFrozen', ha='center', va='center', fontsize=9,
                        bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.7))
            else:
                # 没有冻结，全部显示
                line_enh, = ax2_enh.plot(epochs, enhancement_losses, 
                                        label='Enhancement Loss', color=color_enh, 
                                        linewidth=2, marker='s', markersize=5, linestyle='--')
            
            ax2_enh.set_ylabel('Enhancement Loss', color=color_enh, fontsize=12)
            ax2_enh.tick_params(axis='y', labelcolor=color_enh)
            
            # 合并图例
            lines = [line_det, line_enh]
            labels = [line_det.get_label(), line_enh.get_label()]
            ax2.legend(lines, labels, loc='upper right', fontsize=9)
            
            ax2_det.set_title('Detection vs Enhancement Loss', fontsize=14, fontweight='bold')
            ax2_det.grid(True, alpha=0.3)
            
            # 添加阶段信息
            if freeze_at_start and len(epochs) > detector_only_epochs:
                info_text = f"Frozen: Epochs 1-{detector_only_epochs}\n"
                info_text += f"Active: Epochs {detector_only_epochs+1}-{len(epochs)}"
                ax2.text(0.02, 0.98, info_text, transform=ax2.transAxes,
                        verticalalignment='top', fontsize=9,
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        else:
            ax2.text(0.5, 0.5, 'No detection/enhancement loss data', 
                    ha='center', va='center', transform=ax2.transAxes, fontsize=12)
            ax2.set_title('Detection vs Enhancement Loss', fontsize=14, fontweight='bold')
            ax2.axis('off')
    else:
        ax2.text(0.5, 0.5, 'No detection/enhancement loss data', 
                ha='center', va='center', transform=ax2.transAxes, fontsize=12)
        ax2.set_title('Detection vs Enhancement Loss', fontsize=14, fontweight='bold')
        ax2.axis('off')
    
    # 3. 检测损失分量 (0,2)
    ax3 = axes[0, 2]
    detection_components = ['loss_classifier', 'loss_box_reg', 
                           'loss_objectness', 'loss_rpn_box_reg']
    colors = ['blue', 'green', 'orange', 'purple']
    
    has_detection_data = False
    for key, color in zip(detection_components, colors):
        if key in train_losses and train_losses[key]:
            has_detection_data = True
            epochs = range(1, len(train_losses[key]) + 1)
            ax3.plot(epochs, train_losses[key], label=key.replace('loss_', '').replace('_', ' ').title(),
                    color=color, marker='o', alpha=0.7, linewidth=2, markersize=4)
    
    if has_detection_data:
        ax3.set_xlabel('Epoch', fontsize=12)
        ax3.set_ylabel('Loss', fontsize=12)
        ax3.set_title('Detection Loss Components', fontsize=14, fontweight='bold')
        ax3.legend(fontsize=9)
        ax3.grid(True, alpha=0.3)
    else:
        ax3.text(0.5, 0.5, 'No detection component data', 
                ha='center', va='center', transform=ax3.transAxes, fontsize=12)
        ax3.set_title('Detection Loss Components', fontsize=14, fontweight='bold')
        ax3.axis('off')
    
    # ===================== 第二行 =====================
    
    # 4. 验证mAP曲线 (1,0)
    ax4 = axes[1, 0]
    if val_mAP_scores:
        epochs = range(1, len(val_mAP_scores) + 1)
        line_map, = ax4.plot(epochs, val_mAP_scores, label='Validation mAP', 
                            color='green', linewidth=2, marker='s', markersize=6)
        
        best_mAP = max(val_mAP_scores)
        best_epoch = val_mAP_scores.index(best_mAP) + 1
        point_best, = ax4.plot(best_epoch, best_mAP, 'r*', markersize=15, 
                              label=f'Best mAP: {best_mAP:.3f}')
        
        ax4.set_xlabel('Epoch', fontsize=12)
        ax4.set_ylabel('mAP', fontsize=12)
        ax4.set_title('Validation mAP Progress', fontsize=14, fontweight='bold')
        ax4.legend(handles=[line_map, point_best], fontsize=9)
        ax4.grid(True, alpha=0.3)
        
        # 添加最佳mAP标注
        ax4.text(0.02, 0.98, f'Best: {best_mAP:.3f} (Epoch {best_epoch})\nFinal: {val_mAP_scores[-1]:.3f}', 
                transform=ax4.transAxes, verticalalignment='top', fontsize=9,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    else:
        ax4.text(0.5, 0.5, 'No validation mAP data', 
                ha='center', va='center', transform=ax4.transAxes, fontsize=12)
        ax4.set_title('Validation mAP Progress', fontsize=14, fontweight='bold')
        ax4.axis('off')
    
    # 5. 检测损失与学习率关系 (1,1)
    ax5 = axes[1, 1]
    if learning_rate_history and 'detector' in learning_rate_history and \
       'detection' in train_losses and train_losses['detection']:
        
        epochs = range(1, len(learning_rate_history['detector']) + 1)
        
        # 双Y轴图表
        ax5_det = ax5
        ax5_lr = ax5.twinx()
        
        # 检测损失（左轴）
        line_det_loss, = ax5_det.plot(epochs, train_losses['detection'], 
                                     label='Detection Loss', color='orange', 
                                     linewidth=2, marker='o', markersize=5)
        ax5_det.set_xlabel('Epoch', fontsize=12)
        ax5_det.set_ylabel('Detection Loss', color='orange', fontsize=12)
        ax5_det.tick_params(axis='y', labelcolor='orange')
        
        # 检测头学习率（右轴，对数尺度）
        line_det_lr, = ax5_lr.plot(epochs, learning_rate_history['detector'], 
                                  label='Detector LR', color='purple', 
                                  linewidth=2, marker='s', markersize=5, linestyle='--')
        ax5_lr.set_ylabel('Detector Learning Rate', color='purple', fontsize=12)
        ax5_lr.tick_params(axis='y', labelcolor='purple')
        ax5_lr.set_yscale('log')
        
        # 合并图例
        lines = [line_det_loss, line_det_lr]
        labels = [line_det_loss.get_label(), line_det_lr.get_label()]
        ax5.legend(lines, labels, loc='upper right', fontsize=9)
        
        ax5.set_title('Detection Loss vs Detector LR', fontsize=14, fontweight='bold')
        ax5_det.grid(True, alpha=0.3)
    else:
        ax5.text(0.5, 0.5, 'No detector LR or detection loss data', 
                ha='center', va='center', transform=ax5.transAxes, fontsize=12)
        ax5.set_title('Detection Loss vs Detector LR', fontsize=14, fontweight='bold')
        ax5.axis('off')
    
    # 6. 检测损失与增强损失占比饼状图 (1,2) - 修改：取联合阶段中所有的检测损失总和和所有增强损失总和
    ax6 = axes[1, 2]
    if 'detection' in train_losses and 'enhancement' in train_losses:
        if train_losses['detection'] and train_losses['enhancement']:
            # 获取配置参数
            detector_only_epochs = getattr(Config, 'DETECTOR_ONLY_EPOCHS', 4)
            freeze_at_start = getattr(Config, 'FREEZE_ENHANCEMENT_AT_START', True)
            enh_weight = getattr(Config, 'ENHANCEMENT_LOSS_WEIGHT', 0.1)
            
            detection_losses = train_losses['detection']
            enhancement_losses = train_losses['enhancement']
            
            if freeze_at_start and len(detection_losses) > detector_only_epochs:
                # 只计算联合训练阶段的损失
                joint_detection_losses = detection_losses[detector_only_epochs:]  # 从联合训练阶段开始
                joint_enhancement_losses = enhancement_losses[detector_only_epochs:]
                
                # 计算总和
                total_joint_detection = sum(joint_detection_losses)
                total_joint_enhancement = sum(joint_enhancement_losses) * enh_weight
                
                # 计算阶段信息
                joint_start = detector_only_epochs + 1
                joint_end = len(detection_losses)
                joint_epochs_count = joint_end - detector_only_epochs
                
                # 显示阶段信息
                phase_info = f"Joint Training Phase:\n"
                phase_info += f"Epochs {joint_start}-{joint_end}\n"
                phase_info += f"({joint_epochs_count} epochs)"
                
                ax6.text(0.5, -0.15, phase_info, transform=ax6.transAxes,
                        ha='center', va='top', fontsize=10,
                        bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.3))
            else:
                # 没有冻结，计算所有epoch
                total_joint_detection = sum(detection_losses)
                total_joint_enhancement = sum(enhancement_losses) * enh_weight
                
                # 显示阶段信息
                phase_info = f"Full Training:\n"
                phase_info += f"All {len(detection_losses)} epochs"
                
                ax6.text(0.5, -0.15, phase_info, transform=ax6.transAxes,
                        ha='center', va='top', fontsize=10,
                        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
            
            total_joint_loss = total_joint_detection + total_joint_enhancement
            
            if total_joint_loss > 0:
                sizes = [total_joint_detection, total_joint_enhancement]
                det_percent = total_joint_detection / total_joint_loss * 100
                enh_percent = total_joint_enhancement / total_joint_loss * 100
                
                labels = [f'Detection\n{det_percent:.1f}%', 
                         f'Enhancement\n{enh_percent:.1f}%']
                colors_pie = ['#4C72B0', '#C44E52']  # 优化的颜色
                explode = (0.05, 0.05)  # 轻微突出
                
                # 绘制饼状图
                wedges, texts, autotexts = ax6.pie(sizes, explode=explode, labels=labels, 
                                                  colors=colors_pie, autopct='%1.1f%%', 
                                                  shadow=True, startangle=90, 
                                                  textprops={'fontsize': 10})
                
                # 美化文本
                for autotext in autotexts:
                    autotext.set_color('white')
                    autotext.set_fontweight('bold')
                
                # 添加详细数值
                detail_text = f"Detection Sum: {total_joint_detection:.2f}\n"
                detail_text += f"Enhancement Sum: {total_joint_enhancement:.2f}\n"
                detail_text += f"Enh Weight: {enh_weight}"
                
                ax6.text(0.5, -0.25, detail_text, transform=ax6.transAxes,
                        ha='center', va='top', fontsize=10,
                        bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.5))
                
                ax6.set_title('Loss Distribution (Joint Phase Sum)', fontsize=14, fontweight='bold')
                
                # 记录用于打印的统计信息
                ax6._detection_sum = total_joint_detection
                ax6._enhancement_sum = total_joint_enhancement
                ax6._detection_percent = det_percent
                ax6._enhancement_percent = enh_percent
            else:
                ax6.text(0.5, 0.5, 'No valid loss data for pie chart', 
                        ha='center', va='center', transform=ax6.transAxes, fontsize=12)
                ax6.set_title('Loss Distribution (Joint Phase Sum)', fontsize=14, fontweight='bold')
                ax6.axis('off')
        else:
            ax6.text(0.5, 0.5, 'No detection/enhancement loss data', 
                    ha='center', va='center', transform=ax6.transAxes, fontsize=12)
            ax6.set_title('Loss Distribution (Joint Phase Sum)', fontsize=14, fontweight='bold')
            ax6.axis('off')
    else:
        ax6.text(0.5, 0.5, 'No detection/enhancement loss data', 
                ha='center', va='center', transform=ax6.transAxes, fontsize=12)
        ax6.set_title('Loss Distribution (Joint Phase Sum)', fontsize=14, fontweight='bold')
        ax6.axis('off')
    
    # ===================== 整体设置 =====================
    
    # 添加配置信息在图下方
    config_text = f"Config: {Config.ENHANCEMENT_METHOD} | "
    config_text += f"Enh Weight: {Config.ENHANCEMENT_LOSS_WEIGHT} | "
    config_text += f"Perceptual Loss: {Config.USE_PERCEPTUAL_LOSS}"
    if Config.USE_PERCEPTUAL_LOSS:
        config_text += f" (Weight: {Config.PERCEPTUAL_LOSS_WEIGHT})"
    
    fig.text(0.5, 0.02, config_text, ha='center', fontsize=11,
            bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.5))
    
    # 添加整体标题
    plt.suptitle(f'Multi-Task Model Training Analysis', 
                fontsize=18, fontweight='bold', y=0.98)
    
    # 调整子图间距，避免拥挤
    plt.subplots_adjust(left=0.06, right=0.98, bottom=0.08, top=0.92, 
                       wspace=0.25, hspace=0.3)  # 增加水平和垂直间距
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"多任务损失曲线已保存到: {save_path}")
    
    # 打印关键统计数据
    print("\n" + "="*60)
    print("多任务训练关键统计:")
    print("="*60)
    
    if 'total' in train_losses and train_losses['total']:
        print(f"最终总损失: {train_losses['total'][-1]:.4f}")
    
    if 'detection' in train_losses and train_losses['detection']:
        print(f"最终检测损失: {train_losses['detection'][-1]:.4f}")
    
    if 'enhancement' in train_losses and train_losses['enhancement']:
        print(f"最终增强损失: {train_losses['enhancement'][-1]:.4f}")
        print(f"增强损失权重: {Config.ENHANCEMENT_LOSS_WEIGHT}")
        print(f"加权增强损失: {train_losses['enhancement'][-1] * Config.ENHANCEMENT_LOSS_WEIGHT:.4f}")
    
    if val_mAP_scores:
        print(f"最佳验证mAP: {max(val_mAP_scores):.4f} (epoch {val_mAP_scores.index(max(val_mAP_scores)) + 1})")
        print(f"最终验证mAP: {val_mAP_scores[-1]:.4f}")
    
    # 计算损失占比（从饼图中获取）
    if hasattr(ax6, '_detection_sum'):
        print(f"\n联合训练阶段损失统计:")
        print(f"检测损失总和: {ax6._detection_sum:.4f}")
        print(f"增强损失总和（加权）: {ax6._enhancement_sum:.4f}")
        print(f"检测损失占比: {ax6._detection_percent:.1f}%")
        print(f"增强损失占比: {ax6._enhancement_percent:.1f}%")
    
    print("="*60)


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

def visualize_sample_predictions(model, dataloader, num_samples=3, save_path="sample_predictions.png"):
    """
    可视化样本预测结果（用于调试）
    
    Args:
        model: 训练好的模型
        dataloader: 数据加载器
        num_samples: 可视化样本数
        save_path: 保存路径
    """
    model.eval()
    
    # 获取一批数据
    images, targets = next(iter(dataloader))
    
    # 限制样本数
    images = images[:num_samples]
    targets = targets[:num_samples]
    
    fig, axes = plt.subplots(num_samples, 3, figsize=(15, 5*num_samples))
    
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(num_samples):
        img = images[i]
        target = targets[i]
        
        # 原始图像
        img_np = img.permute(1, 2, 0).cpu().numpy()
        axes[i, 0].imshow(img_np)
        axes[i, 0].set_title(f"原始图像 {i+1}")
        
        # 真实标注
        if len(target['boxes']) > 0:
            for box, label in zip(target['boxes'], target['labels']):
                x1, y1, x2, y2 = box
                rect = plt.Rectangle((x1, y1), x2-x1, y2-y1, 
                                   linewidth=2, edgecolor='green', facecolor='none')
                axes[i, 0].add_patch(rect)
                axes[i, 0].text(x1, y1, Config.CLASS_NAMES[label.item()], 
                              bbox=dict(facecolor='green', alpha=0.5))
        
        # 预测结果
        with torch.no_grad():
            results = model([img.to(Config.DEVICE)])
        
        if isinstance(results, tuple):
            detections, enhanced_img = results
            detections = detections[0]
            
            # 增强图像
            enhanced_np = enhanced_img[0].permute(1, 2, 0).cpu().numpy()
            axes[i, 1].imshow(enhanced_np)
            axes[i, 1].set_title(f"增强图像 {i+1}")
        else:
            detections = results[0]
        
        # 预测图像
        axes[i, 2].imshow(img_np)
        axes[i, 2].set_title(f"预测结果 {i+1}")
        
        if 'boxes' in detections and len(detections['boxes']) > 0:
            for box, score, label in zip(detections['boxes'], detections['scores'], detections['labels']):
                if score > 0.5:  # 只显示高置信度预测
                    x1, y1, x2, y2 = box
                    rect = plt.Rectangle((x1, y1), x2-x1, y2-y1, 
                                       linewidth=2, edgecolor='red', facecolor='none')
                    axes[i, 2].add_patch(rect)
                    axes[i, 2].text(x1, y1, 
                                  f"{Config.CLASS_NAMES[label.item()]}: {score:.2f}", 
                                  bbox=dict(facecolor='red', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"样本预测可视化已保存到: {save_path}")
    
def save_multi_task_model(model, optimizer, epoch, total_loss, detection_loss, 
                         enhancement_loss, mAP=None, is_best=False, is_latest=False):
    """
    保存多任务模型检查点
    
    Args:
        model: 多任务模型
        optimizer: 优化器
        epoch: 当前轮数
        total_loss: 总损失
        detection_loss: 检测损失
        enhancement_loss: 增强损失
        mAP: 当前mAP分数
        is_best: 是否是最佳模型
        is_latest: 是否保存为最新模型
    """
    # 创建检查点数据
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'total_loss': total_loss,
        'detection_loss': detection_loss,
        'enhancement_loss': enhancement_loss,
        'mAP': mAP,
        'config': {
            'num_classes': Config.NUM_CLASSES,
            'class_names': Config.CLASS_NAMES,
            'enhancement_method': Config.ENHANCEMENT_METHOD,
            'enhancement_loss_weight': Config.ENHANCEMENT_LOSS_WEIGHT,
            'use_simple_enhancement_head': Config.USE_SIMPLE_ENHANCEMENT_HEAD,
            'freeze_enhancement_at_start': Config.FREEZE_ENHANCEMENT_AT_START,
        }
    }
    
    # 保存常规检查点
    torch.save(checkpoint, Config.MULTI_TASK_MODEL_SAVE_PATH)
    print(f"多任务模型检查点已保存到: {Config.MULTI_TASK_MODEL_SAVE_PATH}")
    
    # 如果是最佳模型，额外保存
    if is_best:
        torch.save(checkpoint, Config.MULTI_TASK_BEST_MODEL_PATH)
        print(f"🎉 最佳多任务模型已保存到: {Config.MULTI_TASK_BEST_MODEL_PATH}")
        
        # 如果配置要求，单独保存增强头权重
        if Config.SAVE_ENHANCEMENT_HEAD_ONLY and hasattr(model, 'enhancement_head'):
            enhancement_head_state = {
                'enhancement_head_state_dict': model.enhancement_head.state_dict(),
                'epoch': epoch,
                'enhancement_loss': enhancement_loss,
                'config': checkpoint['config']
            }
            torch.save(enhancement_head_state, Config.ENHANCEMENT_HEAD_BEST_PATH)
            print(f"  最佳增强头权重已保存到: {Config.ENHANCEMENT_HEAD_BEST_PATH}")
    
    # 如果是最新模型，额外保存
    if is_latest:
        torch.save(checkpoint, Config.MULTI_TASK_LATEST_MODEL_PATH)
        print(f"最新多任务模型已保存到: {Config.MULTI_TASK_LATEST_MODEL_PATH}")


def load_multi_task_model(model_path, model=None, optimizer=None, device=None):
    """
    加载多任务模型检查点
    
    Args:
        model_path: 模型文件路径
        model: 模型实例（如果为None则只返回检查点）
        optimizer: 优化器实例（可选）
        device: 设备
    
    Returns:
        加载的模型和优化器（如果提供了的话），或者检查点字典
    """
    if device is None:
        device = Config.DEVICE
    
    # 加载检查点
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    print(f"从 {model_path} 加载检查点:")
    print(f"  训练轮数: {checkpoint.get('epoch', 'N/A')}")
    print(f"  总损失: {checkpoint.get('total_loss', 'N/A'):.4f}")
    print(f"  检测损失: {checkpoint.get('detection_loss', 'N/A'):.4f}")
    print(f"  增强损失: {checkpoint.get('enhancement_loss', 'N/A'):.4f}")
    print(f"  mAP: {checkpoint.get('mAP', 'N/A'):.4f}")
    
    # 如果提供了模型，加载状态字典
    if model is not None:
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        print("  模型权重已加载")
    
    # 如果提供了优化器，加载优化器状态
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print("  优化器状态已加载")
    
    # 返回检查点
    return checkpoint


def save_enhancement_head_only(model, epoch, enhancement_loss, is_best=False):
    """
    单独保存增强头权重
    
    Args:
        model: 多任务模型
        epoch: 当前轮数
        enhancement_loss: 增强损失
        is_best: 是否是最佳增强头
    """
    if not hasattr(model, 'enhancement_head'):
        print("警告: 模型没有增强头属性")
        return
    
    # 创建增强头检查点
    checkpoint = {
        'enhancement_head_state_dict': model.enhancement_head.state_dict(),
        'epoch': epoch,
        'enhancement_loss': enhancement_loss,
        'config': {
            'enhancement_method': Config.ENHANCEMENT_METHOD,
            'use_simple_enhancement_head': Config.USE_SIMPLE_ENHANCEMENT_HEAD,
        }
    }
    
    # 保存增强头权重
    torch.save(checkpoint, Config.ENHANCEMENT_HEAD_SAVE_PATH)
    print(f"增强头权重已保存到: {Config.ENHANCEMENT_HEAD_SAVE_PATH}")
    
    # 如果是最佳，额外保存
    if is_best:
        torch.save(checkpoint, Config.ENHANCEMENT_HEAD_BEST_PATH)
        print(f"🎉 最佳增强头权重已保存到: {Config.ENHANCEMENT_HEAD_BEST_PATH}")


def load_enhancement_head_only(model_path, model):
    """
    单独加载增强头权重
    
    Args:
        model_path: 增强头权重文件路径
        model: 多任务模型
    
    Returns:
        加载的检查点
    """
    if not hasattr(model, 'enhancement_head'):
        print("错误: 模型没有增强头属性")
        return None
    
    # 加载检查点
    checkpoint = torch.load(model_path, map_location=Config.DEVICE, weights_only=False)
    
    print(f"从 {model_path} 加载增强头权重:")
    print(f"  训练轮数: {checkpoint.get('epoch', 'N/A')}")
    print(f"  增强损失: {checkpoint.get('enhancement_loss', 'N/A'):.4f}")
    
    # 加载增强头权重
    model.enhancement_head.load_state_dict(checkpoint['enhancement_head_state_dict'])
    print("  增强头权重已加载")
    
    return checkpoint


def print_model_info(checkpoint):
    """打印模型检查点信息"""
    print("="*60)
    print("模型检查点信息")
    print("="*60)
    
    if 'epoch' in checkpoint:
        print(f"训练轮数: {checkpoint['epoch']}")
    
    if 'total_loss' in checkpoint:
        print(f"总损失: {checkpoint['total_loss']:.4f}")
    
    if 'detection_loss' in checkpoint:
        print(f"检测损失: {checkpoint['detection_loss']:.4f}")
    
    if 'enhancement_loss' in checkpoint:
        print(f"增强损失: {checkpoint['enhancement_loss']:.4f}")
    
    if 'mAP' in checkpoint:
        print(f"mAP: {checkpoint['mAP']:.4f}")
    
    if 'config' in checkpoint:
        config = checkpoint['config']
        print(f"配置信息:")
        if 'num_classes' in config:
            print(f"  类别数量: {config['num_classes']}")
        if 'enhancement_method' in config:
            print(f"  增强算法: {config['enhancement_method']}")
        if 'enhancement_loss_weight' in config:
            print(f"  增强损失权重: {config['enhancement_loss_weight']}")
    
    print("="*60)