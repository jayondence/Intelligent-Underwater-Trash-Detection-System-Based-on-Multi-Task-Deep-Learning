# utils/evaluation.py
"""评估工具函数 - 检测和增强评估分离"""
import torch
import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Any, Tuple
import cv2
import matplotlib.pyplot as plt
from tqdm import tqdm
import torch.nn.functional as F


from .logging import get_logger

logger = get_logger(__name__)

class DetectionEvaluator:
    """检测评估器 - 封装检测评估逻辑"""
    
    def __init__(self, eval_config: Dict[str, Any], class_names: List[str] = None):
        self.config = eval_config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 🆕 新增：类别名称配置
        self.class_names = class_names or [f"class_{i}" for i in range(22)]  # 默认值
        logger.info(f"检测评估器初始化: {len(self.class_names)} 个类别")
        
    @staticmethod
    def calculate_iou(boxA: List[float], boxB: List[float]) -> float:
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
    
    @staticmethod
    def simple_nms(heatmap: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
        """简单的非极大值抑制"""
        pad = (kernel_size - 1) // 2
        hmax = torch.nn.functional.max_pool2d(
            heatmap.unsqueeze(0).unsqueeze(0), 
            (kernel_size, kernel_size), stride=1, padding=pad
        )
        keep = (hmax == heatmap.unsqueeze(0).unsqueeze(0)).float()
        return heatmap * keep.squeeze()
    
    def extract_predictions(self, obj_logits, box_reg) -> Tuple[List, List]:
        """提取预测结果 - 修复多尺度支持"""
        detection_cfg = self.config.get('detection', {})
        heatmap_threshold = detection_cfg.get('heatmap_threshold', 0.3)
        nms_threshold = detection_cfg.get('nms_threshold', 0.5)
        use_regression = detection_cfg.get('use_regression', True)
        fixed_box_size = detection_cfg.get('fixed_box_size', 0.1)
        
        # 🎯 修复：处理多尺度 obj_logits
        if isinstance(obj_logits, list):
            # 使用最高分辨率的输出（通常是最后一个）
            if len(obj_logits) == 0:
                return [], []
            obj_logits = obj_logits[-1]  # 选择最后一个尺度
            # 如果 box_reg 也是列表，选择对应的尺度
            if box_reg is not None and isinstance(box_reg, list) and len(box_reg) > 0:
                box_reg = box_reg[-1]
        
        # 🎯 安全检查
        if obj_logits is None:
            return [], []
        
        batch_size = obj_logits.shape[0]
        pred_boxes_list = []
        pred_scores_list = []
        pred_classes_list = []  # 🆕 新增：预测类别列表
        
        # 应用sigmoid获取热图
        heatmap = torch.sigmoid(obj_logits)
        
        for b in range(batch_size):
            # 🎯 修复：确保正确获取热图
            if heatmap.shape[1] > 0:  # 有多个通道
                batch_heatmap = heatmap[b, 0]  # [H, W] - 使用第一个通道
            else:
                batch_heatmap = heatmap[b]  # 如果只有一个通道
            
            # 应用NMS
            if nms_threshold > 0:
                nms_heatmap = self.simple_nms(batch_heatmap)
            else:
                nms_heatmap = batch_heatmap
            
            # 找到热图中的局部极大值点
            H, W = nms_heatmap.shape
            pred_mask = nms_heatmap > heatmap_threshold
            pred_indices = torch.nonzero(pred_mask, as_tuple=False)
            
            boxes = []
            scores = []
            class_indices = []  # 🆕 新增：存储类别索引
            
            for idx in pred_indices:
                y, x = idx[0].item(), idx[1].item()
                confidence = nms_heatmap[y, x].item()

                # 🆕 新增：这里假设是单类别检测，如果是多类别需要修改
                # 当前配置中 num_classes=1，所以所有预测都是同一类别
                # class_idx = 0  # 单类别检测的默认类别索引
                
                # 如果是多类别检测，需要根据obj_logits的通道数确定类别
                if obj_logits.shape[1] > 1:  # 多类别
                     class_idx = torch.argmax(obj_logits[b, :, y, x]).item()
                else:  # 单类别
                     class_idx = 0
                
                # 基于热图位置生成边界框
                cx = x / W
                cy = y / H
                
                # 使用固定大小的框
                box_size = fixed_box_size
                x1 = max(0.0, cx - box_size/2)
                y1 = max(0.0, cy - box_size/2)
                x2 = min(1.0, cx + box_size/2)
                y2 = min(1.0, cy + box_size/2)
                
                boxes.append([x1, y1, x2, y2])
                scores.append(confidence)
                class_indices.append(class_idx)  # 🆕 存储类别索引
            
            # 按置信度排序
            if len(scores) > 0:
                # 🎯 修复：使用 torch 操作而不是 numpy
                scores_tensor = torch.tensor(scores)
                sorted_indices = torch.argsort(scores_tensor, descending=True)
                max_predictions = detection_cfg.get('max_predictions_per_image', 10)
                if max_predictions > 0 and len(sorted_indices) > max_predictions:
                    sorted_indices = sorted_indices[:max_predictions]
                
                # 重新排序 boxes、scores 和 class_indices
                boxes = [boxes[i] for i in sorted_indices]
                scores = [scores[i] for i in sorted_indices]
                class_indices = [class_indices[i] for i in sorted_indices]  # 🆕 排序类别索引
            else:
                boxes = []
                scores = []
                class_indices = []
            
            # 🎯 修复：转换为 numpy 数组（如果需要）
            pred_boxes_list.append(np.array(boxes) if boxes else np.array([]))
            pred_scores_list.append(np.array(scores) if scores else np.array([]))
            pred_classes_list.append(np.array(class_indices) if class_indices else np.array([]))  # 🆕
        
        return pred_boxes_list, pred_scores_list, pred_classes_list  # 🆕 返回三个值
    
    def compute_metrics(self, all_gts: List, all_preds: List) -> Dict[str, Any]:
        """计算检测指标 - 修复版本"""
        iou_threshold = self.config.get('iou_threshold', 0.3)
        
        # 🆕 正确适配新的all_preds格式
        if all_preds and len(all_preds[0]) == 3:
            # 新格式：只使用 boxes 和 scores 进行指标计算
            all_preds_for_metrics = [(preds, scores) for preds, scores, _ in all_preds]
        else:
            # 旧格式：直接使用
            all_preds_for_metrics = all_preds
        
        tp, fp, total_gt = 0, 0, 0
        matched_pairs = []
        
        # 🆕 使用适配后的数据进行计算
        for i, (gts, (preds, scores)) in enumerate(zip(all_gts, all_preds_for_metrics)):
            total_gt += len(gts)
            gt_matched = np.zeros(len(gts), dtype=bool)
            
            # 按置信度排序预测
            if len(preds) > 0:
                sorted_indices = np.argsort(scores)[::-1]
                sorted_preds = preds[sorted_indices]
                sorted_scores = scores[sorted_indices]
                
                for pred_idx, (pred_box, pred_score) in enumerate(zip(sorted_preds, sorted_scores)):
                    best_iou = 0.0
                    best_gt_idx = -1
                    
                    for gt_idx, gt_box in enumerate(gts):
                        if not gt_matched[gt_idx]:
                            iou_val = self.calculate_iou(pred_box, gt_box)
                            if iou_val > best_iou:
                                best_iou = iou_val
                                best_gt_idx = gt_idx
                    
                    if best_iou >= iou_threshold and best_gt_idx != -1:
                        tp += 1
                        gt_matched[best_gt_idx] = True
                        matched_pairs.append((i, best_gt_idx, pred_idx, best_iou, pred_score))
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
        
        # 简化的AP计算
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
    
    def plot_detection_metrics(self, metrics: Dict[str, Any], save_path: Path):
        """绘制检测评估指标图"""
        plt.style.use('default')
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Detection Evaluation Metrics', fontsize=16, fontweight='bold')
        
        # 1. 主要指标雷达图
        ax1 = axes[0, 0]
        categories = ['Precision', 'Recall', 'F1-Score', 'AP']
        values = [metrics['precision'], metrics['recall'], metrics['f1_score'], metrics['AP']]
        
        # 雷达图
        angles = np.linspace(0, 2*np.pi, len(categories), endpoint=False).tolist()
        values += values[:1]  # 闭合雷达图
        angles += angles[:1]
        
        ax1.plot(angles, values, 'o-', linewidth=2, label='Metrics')
        ax1.fill(angles, values, alpha=0.25)
        ax1.set_xticks(angles[:-1])
        ax1.set_xticklabels(categories)
        ax1.set_ylim(0, 1)
        ax1.set_title('Performance Radar Chart')
        ax1.grid(True)
        
        # 2. 检测统计条形图
        ax2 = axes[0, 1]
        detection_stats = {
            'TP': metrics['TP'],
            'FP': metrics['FP'], 
            'FN': metrics['FN']
        }
        colors = ['#2ecc71', '#e74c3c', '#f39c12']
        bars = ax2.bar(detection_stats.keys(), detection_stats.values(), color=colors)
        ax2.set_title('Detection Statistics')
        ax2.set_ylabel('Count')
        
        # 在条形上添加数值
        for bar, value in zip(bars, detection_stats.values()):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    f'{value}', ha='center', va='bottom')
        
        # 3. 精确率-召回率曲线（简化版）
        ax3 = axes[1, 0]
        # 创建简化的PR曲线
        precision_vals = np.linspace(metrics['precision'], 1.0, 10)
        recall_vals = np.linspace(metrics['recall'], 1.0, 10)
        ax3.plot(recall_vals, precision_vals, 'b-', linewidth=2)
        ax3.fill_between(recall_vals, precision_vals, alpha=0.2)
        ax3.set_xlabel('Recall')
        ax3.set_ylabel('Precision')
        ax3.set_title('Precision-Recall Curve')
        ax3.grid(True)
        ax3.set_xlim(0, 1)
        ax3.set_ylim(0, 1)
        
        # 4. 指标数值表格
        ax4 = axes[1, 1]
        ax4.axis('off')
        metric_data = [
            ['Precision', f"{metrics['precision']:.4f}"],
            ['Recall', f"{metrics['recall']:.4f}"],
            ['F1-Score', f"{metrics['f1_score']:.4f}"],
            ['AP', f"{metrics['AP']:.4f}"],
            ['Total GT', f"{metrics['total_GT']}"],
            ['Matched Pairs', f"{metrics['matched_pairs']}"]
        ]
        
        table = ax4.table(cellText=metric_data,
                         colLabels=['Metric', 'Value'],
                         cellLoc='center',
                         loc='center',
                         bbox=[0, 0, 1, 1])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.5)
        ax4.set_title('Detailed Metrics')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"检测评估图表保存到: {save_path}")
    
    def visualize_sample_detections(self, images: List[torch.Tensor], 
                          pred_boxes_list: List, 
                          pred_scores_list: List,   
                          pred_classes_list: List, 
                          gt_boxes_list: List, 
                          gt_classes_list: List,    
                          save_dir: Path, 
                          num_samples: int = 5):
        """可视化样本检测结果 - 使用配置的类别名称"""
        save_dir.mkdir(parents=True, exist_ok=True)

        # 🆕 使用初始化时传入的类别名称
        class_names = self.class_names
        
        # 🆕 定义类别颜色映射
        class_colors = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255),
            (0, 255, 255), (128, 0, 0), (0, 128, 0), (0, 0, 128), (128, 128, 0),
            (128, 0, 128), (0, 128, 128), (192, 192, 192), (128, 128, 128),
            (255, 165, 0), (255, 192, 203), (165, 42, 42), (238, 130, 238),
            (106, 90, 205), (255, 127, 80), (60, 179, 113), (30, 144, 255)
        ]

        # 🆕 如果类别数量超过颜色数量，循环使用颜色
        if len(class_names) > len(class_colors):
            logger.warning(f"类别数量({len(class_names)})超过颜色数量，将循环使用颜色")
            # 扩展颜色列表
            while len(class_colors) < len(class_names):
                class_colors.extend(class_colors)
            class_colors = class_colors[:len(class_names)]
        
        for i in range(min(num_samples, len(images))):
            # 图像处理代码保持不变...
            if isinstance(images[i], torch.Tensor):
                img_tensor = images[i]
                img_np = img_tensor.cpu().numpy().transpose(1, 2, 0)
                if img_np.max() <= 1.0:
                    img_np = (img_np * 255).astype(np.uint8)
                else:
                    img_np = img_np.astype(np.uint8)
            else:
                img_np = images[i]
            
            vis_img = img_np.copy()
            H, W = vis_img.shape[:2]
            
            # 🆕 绘制预测框（带类别标签和置信度）
            pred_boxes = pred_boxes_list[i] if i < len(pred_boxes_list) else []
            pred_scores = pred_scores_list[i] if i < len(pred_scores_list) else []
            pred_classes = pred_classes_list[i] if i < len(pred_classes_list) else []
            
            # 🆕 绘制预测框（使用实际的类别名称）
            for idx, box in enumerate(pred_boxes):
                x1, y1, x2, y2 = box
                x1, x2 = int(x1 * W), int(x2 * W)
                y1, y2 = int(y1 * H), int(y2 * H)
                
                # 获取类别信息
                class_idx = int(pred_classes[idx]) if idx < len(pred_classes) else 0
                confidence = pred_scores[idx] if idx < len(pred_scores) else 0.0
                
                # 🆕 使用配置的类别名称
                if class_idx < len(class_names):
                    class_name = class_names[class_idx]
                else:
                    class_name = f"unknown_{class_idx}"  # 保护机制
                    
                color = class_colors[class_idx % len(class_colors)]
                
                # 绘制边界框
                cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, 2)
                
                # 🆕 添加类别标签和置信度
                label = f"{class_name}: {confidence:.2f}"
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                
                # 标签背景
                cv2.rectangle(vis_img, (x1, y1 - label_size[1] - 5), 
                            (x1 + label_size[0], y1), color, -1)
                # 标签文字
                cv2.putText(vis_img, label, (x1, y1 - 5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # 🆕 绘制真实框（只带类别标签）
            gt_boxes = gt_boxes_list[i] if i < len(gt_boxes_list) else []
            gt_classes = gt_classes_list[i] if i < len(gt_classes_list) else []
            
            # 🆕 绘制真实框（使用实际的类别名称）
            for idx, box in enumerate(gt_boxes):
                x1, y1, x2, y2 = box
                x1, x2 = int(x1 * W), int(x2 * W)
                y1, y2 = int(y1 * H), int(y2 * H)
                
                # 获取真实框类别
                class_idx = int(gt_classes[idx]) if idx < len(gt_classes) else 0
                
                # 🆕 使用配置的类别名称
                if class_idx < len(class_names):
                    class_name = class_names[class_idx]
                else:
                    class_name = f"unknown_{class_idx}"  # 保护机制
                    
                color = (0, 255, 0)  # 真实框统一用绿色
                
                # 绘制边界框
                cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, 2)
                
                # 🆕 添加类别标签（真实框没有置信度）
                label = f"GT: {class_name}"
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                
                # 标签背景
                cv2.rectangle(vis_img, (x1, y2), 
                            (x1 + label_size[0], y2 + label_size[1] + 5), color, -1)
                # 标签文字
                cv2.putText(vis_img, label, (x1, y2 + label_size[1]), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # 保存图像（代码保持不变）
            save_path = save_dir / f"detection_sample_{i}.png"
            if vis_img.shape[-1] == 3:
                vis_img_bgr = cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(save_path), vis_img_bgr)
            else:
                cv2.imwrite(str(save_path), vis_img)
        
        logger.info(f"增强版检测样本可视化保存到: {save_dir} (使用 {len(class_names)} 个类别)")
    
    def evaluate(self, model, dataloader, output_dir: Path) -> Dict[str, Any]:
        """执行检测评估"""
        model.eval()
        all_gts = []
        all_preds = []
        all_images = []  # 保存原始图像张量用于可视化
        all_gt_classes = []  # 🆕 新增：存储真实框的类别
        
        logger.info("开始检测评估...")
        
        max_batches = self.config.get('max_batches', 50)
        num_visualize = self.config.get('num_visualize', 5)
        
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
                
                img = img_tensor.to(self.device)
                outputs = model(img, training_mode=False)
                
                # 提取预测 - 🆕 接收三个返回值
                if 'obj_logits' in outputs and 'box_reg' in outputs:
                    obj_logits = outputs['obj_logits']
                    box_reg = outputs['box_reg']
                    
                    pred_boxes_list, pred_scores_list, pred_classes_list = self.extract_predictions(obj_logits, box_reg)  # 🆕
                else:
                    logger.warning(f"跳过批次 {batch_idx}: 无检测输出")
                    continue
            
                # 处理每个样本
                for b in range(img.shape[0]):
                    # 获取真实标注
                    gt_boxes = np.array([])
                    gt_classes = np.array([])  # 🆕 新增：真实框类别
                    
                    if b < len(det_target) and 'boxes' in det_target[b] and 'labels' in det_target[b]:
                        # 边界框
                        gt_data = det_target[b]['boxes']
                        if isinstance(gt_data, torch.Tensor):
                            gt_boxes = gt_data.cpu().numpy()
                        elif isinstance(gt_data, (list, np.ndarray)):
                            gt_boxes = np.array(gt_data)
                        
                        # 🆕 新增：获取真实框类别
                        gt_labels = det_target[b]['labels']
                        if isinstance(gt_labels, torch.Tensor):
                            gt_classes = gt_labels.cpu().numpy()
                        elif isinstance(gt_labels, (list, np.ndarray)):
                            gt_classes = np.array(gt_labels)
                    
                    # 确保数组维度正确
                    if gt_boxes.ndim == 1 and len(gt_boxes) == 4:
                        gt_boxes = gt_boxes.reshape(1, -1)
                        gt_classes = gt_classes.reshape(1) if gt_classes.size > 0 else np.array([])  # 🆕
                    elif gt_boxes.ndim == 1:
                        gt_boxes = np.array([])
                        gt_classes = np.array([])
                    
                    # 获取预测
                    if b < len(pred_boxes_list):
                        pred_boxes = pred_boxes_list[b]
                        pred_scores = pred_scores_list[b]
                        pred_classes = pred_classes_list[b]  # 🆕 预测类别
                    else:
                        pred_boxes = np.array([])
                        pred_scores = np.array([])
                        pred_classes = np.array([])
                    
                    # 确保pred_boxes是二维数组
                    if pred_boxes.ndim == 1 and len(pred_boxes) == 4:
                        pred_boxes = pred_boxes.reshape(1, -1)
                        pred_classes = pred_classes.reshape(1) if pred_classes.size > 0 else np.array([])  # 🆕
                    elif pred_boxes.ndim == 1:
                        pred_boxes = np.array([])
                        pred_classes = np.array([])
                    
                    all_gts.append(gt_boxes)
                    all_preds.append((pred_boxes, pred_scores, pred_classes))  # 🆕 三个值
                    all_gt_classes.append(gt_classes)  # 🆕 存储真实类别
                    all_images.append(img_tensor[b].cpu())
                
                if batch_idx % 10 == 0:
                    logger.info(f"处理批次 {batch_idx}/{min(len(dataloader), max_batches)}")
                
                # 限制评估样本数量
                if batch_idx >= max_batches:
                    logger.info(f"达到评估批次数量限制: {max_batches}")
                    break
            
            # 计算指标
            metrics = self.compute_metrics(all_gts, all_preds)
            
            # 🆕 修复：正确统计预测框数量（三元组解包）
            total_preds = sum(len(preds) for preds, _, _ in all_preds)  # 🆕 改为三个下划线
            total_gts = sum(len(gts) for gts in all_gts)
            
            logger.info(f"检测评估完成: {len(all_gts)} 个样本")
            logger.info(f"总预测框数: {total_preds}, 总真实框数: {total_gts}")
            
            # 绘制评估图表
            viz_dir = output_dir / "visualizations"
            viz_dir.mkdir(exist_ok=True)
            
            # 绘制指标图表
            self.plot_detection_metrics(metrics, viz_dir / "detection_metrics.png")
            
            # 🆕 修改：传递类别信息给可视化方法
            pred_boxes_only = [preds for preds, _, _ in all_preds]  # 🆕 解包三个值
            pred_scores_only = [scores for _, scores, _ in all_preds]  # 🆕
            pred_classes_only = [classes for _, _, classes in all_preds]  # 🆕
            
            # 可视化样本检测结果 - 🆕 传递更多参数
            self.visualize_sample_detections(
                all_images, 
                pred_boxes_only, 
                pred_scores_only,  # 🆕 新增
                pred_classes_only, # 🆕 新增
                all_gts, 
                all_gt_classes,    # 🆕 新增
                viz_dir,           # 🆕 修复：传递正确的保存目录
                num_visualize
            )
            
            return metrics
            


class EnhancementEvaluator:
    """增强评估器 - 封装增强评估逻辑"""
    
    def __init__(self, eval_config: Dict[str, Any]):
        self.config = eval_config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    @staticmethod
    def compute_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
        """计算PSNR"""
        mse = np.mean((img1.astype(np.float32) - img2.astype(np.float32)) ** 2)
        if mse == 0:
            return float('inf')
        PIXEL_MAX = 255.0
        return 20 * np.log10(PIXEL_MAX / np.sqrt(mse))
    
    @staticmethod
    def compute_ssim(img1: np.ndarray, img2: np.ndarray, window_size: int = 11) -> float:
        """计算SSIM"""
        try:
            # 确保图像是灰度图
            if len(img1.shape) == 3:
                img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
            if len(img2.shape) == 3:
                img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
                        
            img1 = img1.astype(np.float64)
            img2 = img2.astype(np.float64)
                        
            # 常量
            C1 = (0.01 * 255) ** 2
            C2 = (0.03 * 255) ** 2
                        
            # 创建高斯窗口
            window = np.ones((window_size, window_size)) / (window_size ** 2)
                        
            # 计算均值
            mu1 = cv2.filter2D(img1, -1, window)
            mu2 = cv2.filter2D(img2, -1, window)
                        
            # 计算方差和协方差
            mu1_sq = mu1 ** 2
            mu2_sq = mu2 ** 2
            mu1_mu2 = mu1 * mu2
                        
            sigma1_sq = cv2.filter2D(img1 ** 2, -1, window) - mu1_sq
            sigma2_sq = cv2.filter2D(img2 ** 2, -1, window) - mu2_sq
            sigma12 = cv2.filter2D(img1 * img2, -1, window) - mu1_mu2
                        
            # SSIM公式
            ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
            ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
                        
            return float(np.mean(ssim_map))
        except Exception as e:
            logger.warning(f"SSIM计算失败: {e}，使用默认值0.0")
            return 0.0
    
    def plot_enhancement_metrics(self, results: Dict[str, Any], save_path: Path):
        """绘制增强评估指标图"""
        plt.style.use('default')
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Image Enhancement Evaluation Metrics', fontsize=16, fontweight='bold')
        
        # 1. PSNR和SSIM分布
        ax1 = axes[0, 0]
        psnr_values = results.get('psnr_values', [])
        ssim_values = results.get('ssim_values', [])
        
        if psnr_values and ssim_values:
            x = range(len(psnr_values))
            ax1.plot(x, psnr_values, 'b-', label='PSNR', alpha=0.7)
            ax1.set_ylabel('PSNR (dB)', color='b')
            ax1.tick_params(axis='y', labelcolor='b')
            
            ax1_twin = ax1.twinx()
            ax1_twin.plot(x, ssim_values, 'r-', label='SSIM', alpha=0.7)
            ax1_twin.set_ylabel('SSIM', color='r')
            ax1_twin.tick_params(axis='y', labelcolor='r')
            
            ax1.set_xlabel('Sample Index')
            ax1.set_title('PSNR and SSIM Distribution')
            ax1.grid(True, alpha=0.3)
        
        # 2. 指标统计箱线图
        ax2 = axes[0, 1]
        metrics_data = [psnr_values, ssim_values] if psnr_values and ssim_values else []
        metric_names = ['PSNR', 'SSIM']
        
        if metrics_data:
            box_plot = ax2.boxplot(metrics_data, labels=metric_names, patch_artist=True)
            # 设置颜色
            colors = ['lightblue', 'lightcoral']
            for patch, color in zip(box_plot['boxes'], colors):
                patch.set_facecolor(color)
            
            ax2.set_ylabel('Metric Values')
            ax2.set_title('Metrics Distribution Boxplot')
            ax2.grid(True, alpha=0.3)
        
        # 3. 指标数值表格
        ax3 = axes[1, 0]
        ax3.axis('off')
        metric_data = [
            ['PSNR Mean', f"{results['psnr_mean']:.2f} ± {results['psnr_std']:.2f}"],
            ['SSIM Mean', f"{results['ssim_mean']:.3f} ± {results['ssim_std']:.3f}"],
            ['Num Samples', f"{results['num_samples']}"],
            ['Best PSNR', f"{max(psnr_values) if psnr_values else 0:.2f}"],
            ['Best SSIM', f"{max(ssim_values) if ssim_values else 0:.3f}"]
        ]
        
        table = ax3.table(cellText=metric_data,
                         colLabels=['Metric', 'Value'],
                         cellLoc='center',
                         loc='center',
                         bbox=[0, 0, 1, 1])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.5)
        ax3.set_title('Enhancement Metrics Summary')
        
        # 4. PSNR-SSIM散点图
        ax4 = axes[1, 1]
        if psnr_values and ssim_values:
            scatter = ax4.scatter(psnr_values, ssim_values, alpha=0.6, c=range(len(psnr_values)), 
                                cmap='viridis')
            ax4.set_xlabel('PSNR (dB)')
            ax4.set_ylabel('SSIM')
            ax4.set_title('PSNR vs SSIM Correlation')
            ax4.grid(True, alpha=0.3)
            
            # 添加颜色条
            plt.colorbar(scatter, ax=ax4, label='Sample Index')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"增强评估图表保存到: {save_path}")
    
    def visualize_enhancement_results(self, original_imgs: List, enhanced_imgs: List, 
                                target_imgs: List, save_dir: Path, num_samples: int = 5):
        """可视化增强结果对比"""
        save_dir.mkdir(parents=True, exist_ok=True)
        
        for i in range(min(num_samples, len(original_imgs))):
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            def tensor_to_numpy(img_tensor):
                """将张量转换为 numpy 图像"""
                if isinstance(img_tensor, torch.Tensor):
                    img_np = img_tensor.cpu().numpy().transpose(1, 2, 0)
                    # 反标准化
                    if img_np.max() <= 1.0:
                        img_np = (img_np * 255).astype(np.uint8)
                    else:
                        img_np = img_np.astype(np.uint8)
                    return img_np
                else:
                    return img_tensor
            
            # 转换图像格式
            orig_img = tensor_to_numpy(original_imgs[i])
            enh_img = tensor_to_numpy(enhanced_imgs[i])
            
            # 目标图像
            if i < len(target_imgs) and target_imgs[i] is not None:
                target_img = tensor_to_numpy(target_imgs[i])
            else:
                target_img = orig_img
            
            # 计算指标
            psnr_val = self.compute_psnr(target_img, enh_img)
            ssim_val = self.compute_ssim(target_img, enh_img)
            
            # 显示图像
            axes[0].imshow(orig_img)
            axes[0].set_title('Original Image')
            axes[0].axis('off')
            
            axes[1].imshow(enh_img)
            axes[1].set_title(f'Enhanced Image\nPSNR: {psnr_val:.2f}, SSIM: {ssim_val:.3f}')
            axes[1].axis('off')
            
            axes[2].imshow(target_img)
            axes[2].set_title('Target Image')
            axes[2].axis('off')
            
            plt.tight_layout()
            save_path = save_dir / f"enhancement_sample_{i}.png"
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
        
        logger.info(f"增强样本可视化保存到: {save_dir}")
    
    def evaluate(self, model, dataloader, output_dir: Path) -> Dict[str, Any]:
        """执行增强评估"""
        model.eval()
        psnr_list = []
        ssim_list = []
        original_imgs = []
        enhanced_imgs = []
        target_imgs = []
        
        logger.info("开始增强评估...")
        
        num_samples = self.config.get('num_samples', 50)
        
        with torch.no_grad():
            for idx, batch in enumerate(dataloader):
                # 适配不同的数据返回格式
                if len(batch) == 3:
                    img_tensor, det_target, enh_target = batch
                elif len(batch) == 2:
                    img_tensor, targets = batch
                    # 从targets中提取增强目标
                    enh_target = [t.get('enh_image', torch.zeros_like(img_tensor[i])) 
                                 for i, t in enumerate(targets)]
                    enh_target = torch.stack(enh_target)
                else:
                    logger.warning(f"错误的数据格式: 期望2或3个元素，得到{len(batch)}个")
                    continue
                
                img = img_tensor.to(self.device)
                out = model(img, training_mode=False)
                
                # 适配不同的输出键名
                if 'enhanced_img' in out:
                    enhanced = out['enhanced_img']
                elif 'enhanced' in out:
                    enhanced = out['enhanced']
                else:
                    logger.warning(f"模型输出中没有找到增强图像，可用键: {out.keys()}")
                    continue
                
                # 转换为图像格式
                for b in range(img.shape[0]):
                    enhanced_img = (enhanced[b].cpu().numpy().transpose(1,2,0) * 255).astype(np.uint8)
                    
                    # 处理增强目标
                    if isinstance(enh_target, torch.Tensor):
                        target_img = (enh_target[b].cpu().numpy().transpose(1,2,0) * 255).astype(np.uint8)
                    else:
                        # 如果没有增强目标，使用原始图像作为参考
                        target_img = (img_tensor[b].cpu().numpy().transpose(1,2,0) * 255).astype(np.uint8)
                    
                    # 确保图像尺寸一致
                    if enhanced_img.shape != target_img.shape:
                        target_img = cv2.resize(target_img, (enhanced_img.shape[1], enhanced_img.shape[0]))
                    
                    # 计算指标
                    psnr_val = self.compute_psnr(target_img, enhanced_img)
                    ssim_val = self.compute_ssim(target_img, enhanced_img)
                    
                    psnr_list.append(psnr_val)
                    ssim_list.append(ssim_val)
                    
                    # 保存样本用于可视化
                    if len(original_imgs) < 10:  # 只保存前10个样本用于可视化
                        original_imgs.append(img_tensor[b].cpu())
                        enhanced_imgs.append(enhanced[b].cpu())
                        target_imgs.append(enh_target[b].cpu() if isinstance(enh_target, torch.Tensor) else None)
                
                if idx % 10 == 0:
                    logger.info(f"处理样本 {idx}/{min(len(dataloader), num_samples)}: "
                               f"PSNR={psnr_val:.2f}, SSIM={ssim_val:.3f}")
                
                if idx >= num_samples - 1:  # 限制评估数量
                    break
        
        # 汇总结果
        if len(psnr_list) > 0:
            results = {
                'psnr_mean': float(np.mean(psnr_list)),
                'psnr_std': float(np.std(psnr_list)),
                'ssim_mean': float(np.mean(ssim_list)),
                'ssim_std': float(np.std(ssim_list)),
                'num_samples': len(psnr_list),
                'psnr_values': [float(x) for x in psnr_list],
                'ssim_values': [float(x) for x in ssim_list]
            }
        else:
            results = {
                'psnr_mean': 0.0,
                'psnr_std': 0.0,
                'ssim_mean': 0.0,
                'ssim_std': 0.0,
                'num_samples': 0,
                'psnr_values': [],
                'ssim_values': []
            }
            logger.warning("没有有效样本进行评估")
        
        logger.info(f"增强评估完成: {len(psnr_list)} 个样本")
        
        # 绘制评估图表
        viz_dir = output_dir / "visualizations"
        viz_dir.mkdir(exist_ok=True)
        
        # 绘制指标图表
        self.plot_enhancement_metrics(results, viz_dir / "enhancement_metrics.png")
        
        # 可视化增强结果
        if original_imgs and enhanced_imgs:
            self.visualize_enhancement_results(original_imgs, enhanced_imgs, target_imgs,
                                             viz_dir, min(5, len(original_imgs)))
        
        return results

def generate_comprehensive_report(results: dict, output_dir: Path):
    """生成综合评估报告图表"""
    import matplotlib.pyplot as plt
    import numpy as np
    
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger('comprehensive_report')
    
    try:
        # 创建综合性能图表
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        fig.suptitle('Comprehensive Model Evaluation Report', fontsize=16, fontweight='bold')
        
        # 检测性能图表
        if 'detection' in results:
            det_metrics = results['detection']
            det_data = {
                'Precision': det_metrics['precision'],
                'Recall': det_metrics['recall'],
                'F1-Score': det_metrics['f1_score'],
                'AP': det_metrics['AP']
            }
            
            bars = axes[0].bar(det_data.keys(), det_data.values(), 
                              color=['#3498db', '#2ecc71', '#e74c3c', '#f39c12'])
            axes[0].set_title('Detection Performance')
            axes[0].set_ylabel('Score')
            axes[0].set_ylim(0, 1)
            
            # 在条形上添加数值
            for bar, value in zip(bars, det_data.values()):
                axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                            f'{value:.3f}', ha='center', va='bottom')
        
        # 增强性能图表
        if 'enhancement' in results:
            enh_metrics = results['enhancement']
            enh_data = {
                'PSNR': enh_metrics['psnr_mean'],
                'SSIM': enh_metrics['ssim_mean']
            }
            
            bars = axes[1].bar(enh_data.keys(), enh_data.values(),
                              color=['#9b59b6', '#1abc9c'])
            axes[1].set_title('Enhancement Performance')
            axes[1].set_ylabel('Score')
            
            # 在条形上添加数值
            for bar, value in zip(bars, enh_data.values()):
                axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                            f'{value:.2f}', ha='center', va='bottom')
        
        plt.tight_layout()
        report_path = output_dir / "comprehensive_report.png"
        plt.savefig(report_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"综合评估报告保存到: {report_path}")
        
    except Exception as e:
        logger.error(f"生成综合报告时出错: {e}")


class PretrainEnhancerEvaluator(EnhancementEvaluator):
    """预训练增强模型评估器 - 专门用于评估StandaloneEnhancerModel"""
    
    def __init__(self, config=None, device=None):
        # 修复：调用父类的正确初始化方式
        if config is None:
            config = {}
        super().__init__(config)  # 只传递config参数
        self.device = device or self.device  # 使用父类的device或传入的device
        
    def evaluate(self, model, dataloader, output_dir=None):
        """
        评估预训练增强模型
        
        Args:
            model: StandaloneEnhancerModel实例
            dataloader: 数据加载器
            output_dir: 输出目录
            
        Returns:
            dict: 评估结果
        """
        logger.info("开始预训练增强模型评估...")
        
        if output_dir is None:
            output_dir = Path(self.config.get('output_dir', './results/pretrain_enhancer_eval'))
        else:
            output_dir = Path(output_dir)
        
        output_dir.mkdir(parents=True, exist_ok=True)
        vis_dir = output_dir / "visualizations"
        vis_dir.mkdir(parents=True, exist_ok=True)
        
        device = self.device or next(model.parameters()).device
        model = model.to(device)
        model.eval()
        
        psnr_values = []
        ssim_values = []
        num_visualize = self.config.get('num_visualize', 10)
        max_samples = self.config.get('num_samples')
        
        with torch.no_grad():
            sample_count = 0
            for batch_idx, (raw_imgs, ref_imgs) in enumerate(tqdm(dataloader, desc="评估预训练增强模型")):
                raw_imgs = raw_imgs.to(device)
                ref_imgs = ref_imgs.to(device)
                
                # 🆕 关键修复：处理StandaloneEnhancerModel的直接张量输出
                enhanced_imgs = model(raw_imgs)
                
                # 确保我们得到的是张量而不是字典
                if isinstance(enhanced_imgs, dict):
                    enhanced_imgs = enhanced_imgs.get('enhanced_img', enhanced_imgs.get('enhanced'))
                    if enhanced_imgs is None:
                        # 如果字典中没有预期键，取第一个张量值
                        for key, value in enhanced_imgs.items():
                            if isinstance(value, torch.Tensor) and value.dim() == 4:
                                enhanced_imgs = value
                                break
                
                batch_size = raw_imgs.size(0)
                
                for i in range(batch_size):
                    enhanced_img = enhanced_imgs[i].clamp(0, 1)
                    ref_img = ref_imgs[i]
                    
                # 使用PyTorch张量版本的评估函数
                    psnr = calculate_psnr_tensor(enhanced_img, ref_img, data_range=1.0)
                    ssim = calculate_ssim_tensor(enhanced_img, ref_img, data_range=1.0)
                    
                    psnr_values.append(psnr)
                    ssim_values.append(ssim)
                    
                    # 保存可视化结果
                    if sample_count < num_visualize:
                        self.save_comparison(
                            raw_img=raw_imgs[i],
                            enhanced_img=enhanced_img,
                            ref_img=ref_img,
                            save_path=vis_dir / f"sample_{sample_count:03d}.png",
                            psnr=psnr,
                            ssim=ssim
                        )
                    
                    sample_count += 1
                
                # 限制评估样本数量
                if max_samples and sample_count >= max_samples:
                    logger.info(f"达到最大样本数限制: {max_samples}")
                    break
        
        # 计算统计结果
        results = self._compute_statistics(psnr_values, ssim_values, sample_count)
        
        # 保存评估结果
        self._save_results(results, output_dir)
        
        logger.info(f"评估完成: PSNR={results['psnr_mean']:.2f}±{results['psnr_std']:.2f} dB, "
                        f"SSIM={results['ssim_mean']:.3f}±{results['ssim_std']:.3f}")
        
        return results
    
    
    def _compute_statistics(self, psnr_values, ssim_values, num_samples):
        """计算统计结果"""
        return {
            'psnr_mean': float(np.mean(psnr_values)),
            'psnr_std': float(np.std(psnr_values)),
            'ssim_mean': float(np.mean(ssim_values)),
            'ssim_std': float(np.std(ssim_values)),
            'num_samples': num_samples,
            'psnr_values': psnr_values,
            'ssim_values': ssim_values
        }
    
    def _save_results(self, results, output_dir):
        """保存评估结果到文件"""
        # 保存文本结果
        result_file = output_dir / "evaluation_results.txt"
        with open(result_file, 'w', encoding='utf-8') as f:
            f.write("预训练增强模型评估结果\n")
            f.write("=" * 50 + "\n")
            f.write(f"PSNR: {results['psnr_mean']:.2f} ± {results['psnr_std']:.2f} dB\n")
            f.write(f"SSIM: {results['ssim_mean']:.3f} ± {results['ssim_std']:.3f}\n")
            f.write(f"评估样本数: {results['num_samples']}\n")
            f.write("=" * 50 + "\n")
        
        # 保存详细数据
        data_file = output_dir / "detailed_metrics.json"
        with open(data_file, 'w', encoding='utf-8') as f:
            json.dump({
                'psnr_mean': results['psnr_mean'],
                'psnr_std': results['psnr_std'],
                'ssim_mean': results['ssim_mean'],
                'ssim_std': results['ssim_std'],
                'num_samples': results['num_samples']
            }, f, indent=2)
        
        logger.info(f"评估结果已保存至: {output_dir}")
    
    def save_comparison(self, raw_img, enhanced_img, ref_img, save_path, psnr=None, ssim=None):
        """
        保存对比图像 - 重写父类方法以适配预训练模型
        
        Args:
            raw_img: 原始图像 [C, H, W]
            enhanced_img: 增强图像 [C, H, W] 
            ref_img: 参考图像 [C, H, W]
            save_path: 保存路径
            psnr: PSNR值
            ssim: SSIM值
        """
        # 转换为numpy并调整通道顺序
        raw_np = self.tensor_to_numpy(raw_img)
        enhanced_np = self.tensor_to_numpy(enhanced_img)
        ref_np = self.tensor_to_numpy(ref_img)
        
        # 创建对比图
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # 显示原始图像
        axes[0].imshow(raw_np)
        axes[0].set_title("Raw Image", fontsize=12)
        axes[0].axis('off')
        
        # 显示增强图像
        axes[1].imshow(enhanced_np)
        title = "Enhanced Image"
        if psnr is not None and ssim is not None:
            title += f"\nPSNR: {psnr:.2f} dB, SSIM: {ssim:.3f}"
        axes[1].set_title(title, fontsize=12)
        axes[1].axis('off')
        
        # 显示参考图像
        axes[2].imshow(ref_np)
        axes[2].set_title("Reference Image", fontsize=12)
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.debug(f"对比图已保存: {save_path}")

    def tensor_to_numpy(self, tensor):
        """
        将PyTorch张量转换为numpy数组用于可视化
        
        Args:
            tensor: PyTorch张量 [C, H, W] 值范围 [0, 1]
        
        Returns:
            numpy数组 [H, W, C] 值范围 [0, 1]
        """
        # 确保张量在CPU上并且没有梯度
        if tensor.requires_grad:
            tensor = tensor.detach()
        tensor = tensor.cpu()
        
        # 调整通道顺序 [C, H, W] -> [H, W, C]
        if tensor.dim() == 3:
            tensor = tensor.permute(1, 2, 0)
        
        # 转换为numpy并确保值范围正确
        numpy_array = tensor.numpy()
        numpy_array = np.clip(numpy_array, 0, 1)  # 确保在[0,1]范围内
        
        return numpy_array

# 定义专门用于pytorch张量格式的PSNR计算函数
def calculate_psnr_tensor(pred, target, data_range=1.0):
        """
        计算PyTorch张量的PSNR
        
        Args:
            pred: 预测图像 [C, H, W] 或 [B, C, H, W]
            target: 目标图像 [C, H, W] 或 [B, C, H, W] 
            data_range: 数据范围，通常为1.0(归一化)或255.0(0-255)
        
        Returns:
            psnr_value: PSNR值
        """
        # 确保输入在合法范围内
        pred = pred.clamp(0, data_range)
        target = target.clamp(0, data_range)
        
        # 计算MSE
        mse = torch.mean((pred - target) ** 2)
        
        # 避免除零
        if mse == 0:
            return float('inf')
        
        # 计算PSNR
        psnr_value = 20 * torch.log10(data_range / torch.sqrt(mse))
        
        return psnr_value.item()

# 定义专门用于pytorch张量格式的SSIM计算函数
def calculate_ssim_tensor(pred, target, data_range=1.0):
        """
        简化版SSIM计算（基于窗口的近似）
        """
        # 如果是单张图像，增加batch维度
        if pred.dim() == 3:
            pred = pred.unsqueeze(0)
            target = target.unsqueeze(0)
        
        C1 = (0.01 * data_range) ** 2
        C2 = (0.03 * data_range) ** 2
        
        mu_x = F.avg_pool2d(pred, 3, 1, padding=1)
        mu_y = F.avg_pool2d(target, 3, 1, padding=1)
        
        sigma_x = F.avg_pool2d(pred ** 2, 3, 1, padding=1) - mu_x ** 2
        sigma_y = F.avg_pool2d(target ** 2, 3, 1, padding=1) - mu_y ** 2
        sigma_xy = F.avg_pool2d(pred * target, 3, 1, padding=1) - mu_x * mu_y
        
        ssim_map = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / \
                ((mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2))
        
        return ssim_map.mean().item()

# 在文件末尾添加便捷函数
def evaluate_enhancer_pretrained(model, dataloader, config, output_dir):
    """简化版增强评估器 - 使用新的PretrainEnhancerEvaluator"""
    logger.info("开始简化版增强评估...")
    
    # 使用新的评估器
    evaluator = PretrainEnhancerEvaluator(config)
    results = evaluator.evaluate(model, dataloader, output_dir)
    
    return results

def evaluate_detection(model, dataloader, eval_config: Dict[str, Any], output_dir: Path) -> Dict[str, Any]:
    """检测评估入口函数"""
    evaluator = DetectionEvaluator(eval_config)
    return evaluator.evaluate(model, dataloader, output_dir)

def evaluate_enhancement(model, dataloader, eval_config: Dict[str, Any], output_dir: Path) -> Dict[str, Any]:
    """增强评估入口函数"""
    evaluator = EnhancementEvaluator(eval_config)
    return evaluator.evaluate(model, dataloader, output_dir)