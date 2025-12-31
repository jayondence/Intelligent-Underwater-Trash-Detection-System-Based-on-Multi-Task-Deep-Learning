import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import json
import os

from configs.detection_config import Config
from algorigm.dataset_loader.TrashCan_loader import TrashCanDataset, get_transform
from algorigm.models.FasterRCNN.Original_FasterRCNN import load_pretrained_model
from algorigm.utils.FasterRCNN_utils import visualize_predictions, compute_mAP
from pathlib import Path
import seaborn as sns


class Evaluator:
    """Evaluator Class"""
    
    def __init__(self, model_path, save_dir="./results/fasterrcnn_evaluation"):
        self.config = Config
        self.output_dir = save_dir
        
        # Load model
        self.model = load_pretrained_model(model_path)
        
        # Create validation dataset
        self.val_dataset = TrashCanDataset(
            annotation_file=self.config.VAL_JSON,
            img_dir=self.config.VAL_IMG_DIR,
            transforms=get_transform(train=False),
            training=False
        )
        
        # Create data loader
        self.val_loader = torch.utils.data.DataLoader(
            self.val_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=self.config.NUM_WORKERS,
            collate_fn=self._collate_fn  # ✅ 使用静态方法
        )
    
    @staticmethod
    def _collate_fn(batch):
        """静态方法，可以被序列化"""
        return tuple(zip(*batch))
    
    @torch.no_grad()
    def evaluate(self, confidence_threshold=0.5):
        """Evaluate model performance"""
        self.model.eval()
        
        # Store all predictions
        coco_predictions = []
        all_predictions = []
        all_targets = []
        
        print("Starting model evaluation...")
        
        for batch_idx, (images, targets) in enumerate(tqdm(self.val_loader)):
            # Move to device
            images = [img.to(self.config.DEVICE) for img in images]
            
            # Forward pass
            outputs = self.model(images)
            
            # Process predictions for each image
            for i, (output, target) in enumerate(zip(outputs, targets)):
                img_id = target['image_id'].item()
                
                # Filter low confidence predictions
                keep_indices = output['scores'] > confidence_threshold
                boxes = output['boxes'][keep_indices].cpu().numpy()
                scores = output['scores'][keep_indices].cpu().numpy()
                labels = output['labels'][keep_indices].cpu().numpy()
                
                # Convert to COCO format predictions
                for box, score, label in zip(boxes, scores, labels):
                    # COCO format: [x, y, width, height]
                    x1, y1, x2, y2 = box
                    width = x2 - x1
                    height = y2 - y1
                    
                    # Convert continuous ID back to original COCO ID
                    original_label = self.val_dataset.category_ids[label-1]  # -1 because continuous ID starts from 1
                    
                    coco_pred = {
                        'image_id': img_id,
                        'category_id': int(original_label),
                        'bbox': [float(x1), float(y1), float(width), float(height)],
                        'score': float(score)
                    }
                    coco_predictions.append(coco_pred)
                
                # For custom mAP calculation
                all_predictions.append({
                    'boxes': boxes,
                    'scores': scores,
                    'labels': labels
                })
                
                # Collect ground truth annotations
                all_targets.append({
                    'boxes': target['boxes'].cpu().numpy(),
                    'labels': target['labels'].cpu().numpy()
                })
        
        # Calculate COCO metrics using pycocotools
        coco_metrics = self.compute_coco_metrics(coco_predictions)
        
        # Calculate mAP using custom function
        custom_mAP, ap_per_class = compute_mAP(
            all_predictions, all_targets, self.config.CLASS_NAMES
        )
        
        # Print results
        self.print_results(coco_metrics, custom_mAP, ap_per_class)
        
        return coco_metrics, custom_mAP, ap_per_class
    
    def compute_coco_metrics(self, predictions):
        """Calculate metrics using COCO API"""
        # Load COCO annotations
        coco_gt = COCO(self.config.VAL_JSON)
        
        # Save predictions as JSON file
        temp_pred_file = 'temp_predictions.json'
        with open(temp_pred_file, 'w') as f:
            json.dump(predictions, f)
        
        # Load predictions
        coco_pred = coco_gt.loadRes(temp_pred_file)
        
        # Create COCO evaluator
        coco_eval = COCOeval(coco_gt, coco_pred, 'bbox')
        
        # Evaluate
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
        
        # Get results
        metrics = {
            'AP': coco_eval.stats[0],      # AP @ [0.5:0.95]
            'AP50': coco_eval.stats[1],    # AP @ 0.5
            'AP75': coco_eval.stats[2],    # AP @ 0.75
            'AP_small': coco_eval.stats[3],  # AP small
            'AP_medium': coco_eval.stats[4], # AP medium
            'AP_large': coco_eval.stats[5],  # AP large
        }
        
        # Clean up temporary file
        os.remove(temp_pred_file)
        
        return metrics
    
    def print_results(self, coco_metrics, custom_mAP, ap_per_class):
        """Print evaluation results"""
        print("\n" + "="*60)
        print("Model Evaluation Results")
        print("="*60)
        
        print("\nCOCO Evaluation Metrics:")
        print(f"  AP @ [0.5:0.95]: {coco_metrics['AP']:.4f}")
        print(f"  AP @ 0.5: {coco_metrics['AP50']:.4f}")
        print(f"  AP @ 0.75: {coco_metrics['AP75']:.4f}")
        print(f"  AP small: {coco_metrics['AP_small']:.4f}")
        print(f"  AP medium: {coco_metrics['AP_medium']:.4f}")
        print(f"  AP large: {coco_metrics['AP_large']:.4f}")
        
        print(f"\nCustom mAP: {custom_mAP:.4f}")
        
        print("\nAP per Class:")
        for i, ap in enumerate(ap_per_class):
            if i < len(self.config.CLASS_NAMES) and ap > 0:
                print(f"  {self.config.CLASS_NAMES[i]:25s}: {ap:.4f}")
        
        print("="*60)
    
    def visualize_results(self, num_images=5, confidence_threshold=0.5):
        """Visualize prediction results"""
        self.model.eval()
        
        print(f"\nRandomly selecting {num_images} images for visualization...")
        
        # Randomly select images
        indices = np.random.choice(len(self.val_dataset), num_images, replace=False)
        
        for idx in indices:
            # Get image and annotations
            image, target = self.val_dataset[idx]
            
            # Move to device and add batch dimension
            image_tensor = image.unsqueeze(0).to(self.config.DEVICE)
            
            # Predict
            with torch.no_grad():
                output = self.model(image_tensor)[0]
            
            # Filter low confidence predictions
            keep_indices = output['scores'] > confidence_threshold
            boxes = output['boxes'][keep_indices].cpu().numpy()
            scores = output['scores'][keep_indices].cpu().numpy()
            labels = output['labels'][keep_indices].cpu().numpy()
            
            # Get ground truth annotations
            gt_boxes = target['boxes'].cpu().numpy()
            gt_labels = target['labels'].cpu().numpy()
            
            # Visualize
            img_info = self.val_dataset.coco.loadImgs(self.val_dataset.image_ids[idx])[0]
            img_path = os.path.join(self.config.VAL_IMG_DIR, img_info['file_name'])
            
            visualize_predictions(
                img_path,
                boxes, scores, labels,
                gt_boxes, gt_labels,
                self.config.CLASS_NAMES,
                self.config.CLASS_COLORS
            )

    def plot_evaluation_metrics(self, coco_metrics, custom_mAP, ap_per_class):
        """
        Plot evaluation metrics analysis charts
        
        Args:
            coco_metrics: COCO evaluation metrics dictionary
            custom_mAP: custom mAP value
            ap_per_class: AP value for each class
            save_dir: directory to save images
        """
        save_dir = self.output_dir
        
        # Create save directory
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        # Set plotting style
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")
        
        # 1. COCO main metrics bar chart
        self._plot_coco_main_metrics(coco_metrics)
        
        # 2. AP per class bar chart
        self._plot_per_class_ap(ap_per_class)
        
        # 3. COCO metrics radar chart
        self._plot_coco_radar_chart(coco_metrics)
        
        # 4. Comparison chart: COCO AP vs custom mAP
        self._plot_comparison_chart(coco_metrics, custom_mAP)
        
        # 5. Detailed COCO metrics table chart
        self._plot_detailed_metrics_table(coco_metrics, custom_mAP, ap_per_class)
        
        print(f"\nAll analysis charts have been saved to: {self.output_dir}")
    
    def _plot_coco_main_metrics(self, coco_metrics):
        """Plot COCO main metrics bar chart"""
        fig, ax = plt.subplots(figsize=(12, 6))
        save_dir = self.output_dir
        
        # Select main metrics
        main_metrics = ['AP', 'AP50', 'AP75']
        metric_names = ['AP @ [0.5:0.95]', 'AP @ 0.5', 'AP @ 0.75']
        values = [coco_metrics[metric] for metric in main_metrics]
        
        bars = ax.bar(metric_names, values, color=['#3498db', '#2ecc71', '#e74c3c'])
        
        # Add value labels
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{value:.3f}', ha='center', va='bottom', fontsize=10)
        
        ax.set_title('COCO Main Evaluation Metrics', fontsize=14, fontweight='bold', pad=20)
        ax.set_ylabel('Precision Value', fontsize=12)
        ax.set_ylim(0, 1.0)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(f'{save_dir}/coco_main_metrics.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_per_class_ap(self, ap_per_class):
        """Plot AP per class bar chart"""
        save_dir = self.output_dir
        
        # Filter out classes with AP = 0
        valid_indices = [i for i, ap in enumerate(ap_per_class) 
                        if ap > 0 and i < len(self.config.CLASS_NAMES)]
        
        if not valid_indices:
            return
        
        class_names = [self.config.CLASS_NAMES[i] for i in valid_indices]
        ap_values = [ap_per_class[i] for i in valid_indices]
        
        # Sort by AP value
        sorted_indices = sorted(range(len(ap_values)), key=lambda k: ap_values[k])
        class_names = [class_names[i] for i in sorted_indices]
        ap_values = [ap_values[i] for i in sorted_indices]
        
        fig, ax = plt.subplots(figsize=(14, 8))
        
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(class_names)))
        bars = ax.barh(class_names, ap_values, color=colors)
        
        # Add value labels
        for bar, value in zip(bars, ap_values):
            width = bar.get_width()
            ax.text(width + 0.01, bar.get_y() + bar.get_height()/2.,
                   f'{value:.3f}', ha='left', va='center', fontsize=9)
        
        ax.set_xlabel('Average Precision (AP)', fontsize=12)
        ax.set_title('Detection Performance per Class', fontsize=14, fontweight='bold', pad=20)
        ax.set_xlim(0, 1.0)
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        plt.savefig(f'{save_dir}/per_class_ap.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_coco_radar_chart(self, coco_metrics):
        """Plot COCO metrics radar chart"""
        save_dir = self.output_dir
        
        # Select metrics to display
        radar_metrics = ['AP', 'AP50', 'AP75', 'AP_small', 'AP_medium', 'AP_large']
        metric_labels = ['AP', 'AP50', 'AP75', 'AP_small', 'AP_medium', 'AP_large']
        
        values = [coco_metrics[metric] for metric in radar_metrics]
        values.append(values[0])  # Close the radar chart
        
        angles = np.linspace(0, 2 * np.pi, len(radar_metrics), endpoint=False).tolist()
        angles.append(angles[0])
        
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, polar=True)
        
        ax.plot(angles, values, 'o-', linewidth=2, color='#e74c3c')
        ax.fill(angles, values, alpha=0.25, color='#e74c3c')
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metric_labels, fontsize=10)
        ax.set_ylim(0, 1.0)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=8)
        
        ax.set_title('COCO Evaluation Metrics Radar Chart', fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig(f'{save_dir}/coco_radar_chart.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_comparison_chart(self, coco_metrics, custom_mAP):
        """Plot comparison chart"""
        save_dir = self.output_dir
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Left: COCO metrics comparison
        coco_comparison = ['AP', 'AP50', 'AP75']
        coco_values = [coco_metrics[m] for m in coco_comparison]
        
        x_pos = np.arange(len(coco_comparison))
        bars1 = ax1.bar(x_pos - 0.2, coco_values, 0.4, label='COCO Metrics', color='#3498db')
        
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(['AP', 'AP50', 'AP75'], fontsize=11)
        ax1.set_ylabel('Precision Value', fontsize=12)
        ax1.set_title('COCO Metrics Comparison', fontsize=13, fontweight='bold')
        ax1.set_ylim(0, 1.0)
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for bar, value in zip(bars1, coco_values):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{value:.3f}', ha='center', va='bottom', fontsize=9)
        
        # Right: COCO AP vs custom mAP
        metrics = ['COCO AP', 'Custom mAP']
        values = [coco_metrics['AP'], custom_mAP]
        
        colors = ['#3498db', '#2ecc71']
        bars2 = ax2.bar(metrics, values, color=colors)
        
        ax2.set_ylabel('Precision Value', fontsize=12)
        ax2.set_title('COCO AP vs Custom mAP', fontsize=13, fontweight='bold')
        ax2.set_ylim(0, 1.0)
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for bar, value in zip(bars2, values):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{value:.3f}', ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(f'{save_dir}/metrics_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_detailed_metrics_table(self, coco_metrics, custom_mAP, ap_per_class):
        """Plot detailed metrics table chart"""
        save_dir = self.output_dir
        
        fig, ax = plt.subplots(figsize=(12, 10))
        ax.axis('tight')
        ax.axis('off')
        
        # Create table data
        table_data = []
        
        # Part 1: COCO metrics
        table_data.append(['COCO Evaluation Metrics', 'Value'])
        table_data.append(['=' * 30, '=' * 10])
        
        coco_metric_names = {
            'AP': 'AP @ [0.5:0.95]',
            'AP50': 'AP @ 0.5',
            'AP75': 'AP @ 0.75',
            'AP_small': 'AP small',
            'AP_medium': 'AP medium',
            'AP_large': 'AP large'
        }
        
        for key, display_name in coco_metric_names.items():
            table_data.append([display_name, f"{coco_metrics[key]:.4f}"])
        
        table_data.append(['', ''])  # Empty row
        
        # Part 2: Custom metrics
        table_data.append(['Custom Metrics', 'Value'])
        table_data.append(['=' * 30, '=' * 10])
        table_data.append(['Custom mAP', f"{custom_mAP:.4f}"])
        
        table_data.append(['', ''])  # Empty row
        
        # Part 3: AP per class (show top 10)
        table_data.append(['AP per Class (Top 10)', 'Value'])
        table_data.append(['=' * 30, '=' * 10])
        
        # Create list of classes and AP, filter out AP = 0
        class_ap_list = []
        for i, ap in enumerate(ap_per_class):
            if i < len(self.config.CLASS_NAMES) and ap > 0:
                class_ap_list.append((self.config.CLASS_NAMES[i], ap))
        
        # Sort by AP value and take top 10
        class_ap_list.sort(key=lambda x: x[1], reverse=True)
        for i, (class_name, ap) in enumerate(class_ap_list[:10]):
            table_data.append([f"{i+1}. {class_name}", f"{ap:.4f}"])
        
        if len(class_ap_list) > 10:
            table_data.append(['...', '...'])
            table_data.append([f"Total {len(class_ap_list)} classes", f"{np.mean([ap for _, ap in class_ap_list]):.4f}"])
        
        # Create table
        table = ax.table(cellText=table_data, 
                        cellLoc='left', 
                        loc='center',
                        colWidths=[0.6, 0.2])
        
        # Set table style
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.8)
        
        # Set header row style
        for i in range(len(table_data)):
            if '=' in str(table_data[i][0]):
                for j in range(2):
                    table[(i, j)].set_facecolor('#f2f2f2')
            elif i == 0 or i == len(coco_metric_names) + 4 or i == len(coco_metric_names) + 7:
                for j in range(2):
                    table[(i, j)].set_facecolor('#3498db')
                    table[(i, j)].set_text_props(weight='bold', color='white')
        
        plt.title('Detailed Evaluation Metrics Summary', fontsize=16, fontweight='bold', pad=20)
        plt.savefig(f'{save_dir}/detailed_metrics_table.png', dpi=300, bbox_inches='tight')
        plt.close()

    def plot_performance_summary(self, coco_metrics, custom_mAP, ap_per_class):
        """Generate comprehensive performance analysis report chart"""
        # This function integrates all plotting functions
        # and displays all results in a single chart
        
        save_dir = self.output_dir
        
        # Plot all analysis charts
        self.plot_evaluation_metrics(coco_metrics, custom_mAP, ap_per_class)
        
        # Create comprehensive report chart
        self._create_comprehensive_report(coco_metrics, custom_mAP, ap_per_class)
        
        return coco_metrics, custom_mAP, ap_per_class
    
    def _create_comprehensive_report(self, coco_metrics, custom_mAP, ap_per_class):
        """Create comprehensive report chart (single page summary)"""
        fig = plt.figure(figsize=(16, 12))
        
        save_dir = self.output_dir
        
        # 1. COCO main metrics (top left)
        ax1 = plt.subplot(2, 3, 1)
        main_metrics = ['AP', 'AP50', 'AP75']
        metric_names = ['AP', 'AP50', 'AP75']
        values = [coco_metrics[metric] for metric in main_metrics]
        ax1.bar(metric_names, values, color=['#3498db', '#2ecc71', '#e74c3c'])
        ax1.set_title('COCO Main Metrics', fontsize=12, fontweight='bold')
        ax1.set_ylim(0, 1.0)
        ax1.grid(True, alpha=0.3, axis='y')
        
        # 2. Radar chart (top middle)
        ax2 = plt.subplot(2, 3, 2, polar=True)
        radar_metrics = ['AP', 'AP50', 'AP75', 'AP_small', 'AP_medium', 'AP_large']
        values = [coco_metrics[m] for m in radar_metrics]
        values.append(values[0])
        angles = np.linspace(0, 2*np.pi, len(radar_metrics), endpoint=False).tolist()
        angles.append(angles[0])
        ax2.plot(angles, values, 'o-', linewidth=2)
        ax2.fill(angles, values, alpha=0.25)
        ax2.set_title('Metrics Radar Chart', fontsize=12, fontweight='bold')
        
        # 3. Comparison chart (top right)
        ax3 = plt.subplot(2, 3, 3)
        metrics = ['COCO AP', 'Custom mAP']
        values = [coco_metrics['AP'], custom_mAP]
        ax3.bar(metrics, values, color=['#3498db', '#2ecc71'])
        ax3.set_title('AP Comparison', fontsize=12, fontweight='bold')
        ax3.set_ylim(0, 1.0)
        ax3.grid(True, alpha=0.3, axis='y')
        
        # 4. AP per class (full width bottom)
        ax4 = plt.subplot(2, 1, 2)
        valid_indices = [i for i, ap in enumerate(ap_per_class) 
                        if ap > 0 and i < len(self.config.CLASS_NAMES)]
        class_names = [self.config.CLASS_NAMES[i][:15] for i in valid_indices]
        ap_values = [ap_per_class[i] for i in valid_indices]
        
        # Show top 15 classes
        if len(class_names) > 15:
            class_names = class_names[:15] + ['...']
            ap_values = ap_values[:15] + [np.mean(ap_values[15:])]
        
        y_pos = np.arange(len(class_names))
        ax4.barh(y_pos, ap_values, color=plt.cm.viridis(np.linspace(0.3, 0.9, len(class_names))))
        ax4.set_yticks(y_pos)
        ax4.set_yticklabels(class_names)
        ax4.set_xlabel('Average Precision (AP)')
        ax4.set_title('Detection Performance per Class', fontsize=12, fontweight='bold')
        ax4.set_xlim(0, 1.0)
        ax4.grid(True, alpha=0.3, axis='x')
        
        plt.suptitle('Model Performance Analysis Report', fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()
        plt.savefig(f'{save_dir}/comprehensive_report.png', dpi=300, bbox_inches='tight')
        plt.close()


def main():
    """Main function"""
    # Model path
    model_path = Config.BEST_MODEL_PATH
    output_dir = "./results/fasterrcnn_evaluation"
    
    if not os.path.exists(model_path):
        print(f"Model file {model_path} does not exist, please train the model first")
        return
    
    # Create evaluator
    evaluator = Evaluator(model_path, output_dir=output_dir)
    
    # Evaluate model
    coco_metrics, custom_mAP, ap_per_class = evaluator.evaluate(
        confidence_threshold=0.5
    )
    
    # Print results
    evaluator.print_results(coco_metrics, custom_mAP, ap_per_class)
    
    # Plot analysis charts
    print("\nGenerating analysis charts...")
    evaluator.plot_evaluation_metrics(coco_metrics, custom_mAP, ap_per_class)
    
    # Or use the comprehensive report function
    evaluator.plot_performance_summary(coco_metrics, custom_mAP, ap_per_class)
    
    # Visualize results
    evaluator.visualize_results(num_images=3, confidence_threshold=0.5)


if __name__ == "__main__":
    main()