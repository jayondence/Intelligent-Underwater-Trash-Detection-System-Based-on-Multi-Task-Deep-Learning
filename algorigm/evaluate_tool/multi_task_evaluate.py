import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import json
import os
from pathlib import Path
import seaborn as sns
import cv2

from configs.detection_config import Config
from algorigm.dataset_loader.TrashCan_loader import TrashCanDataset, get_transform
from algorigm.models.Multitask_model.multi_task_model import create_multi_task_model
from algorigm.utils.multitask_utils import visualize_predictions, compute_mAP, visualize_detection
from algorigm.utils.enhancement_utils import ImageEnhancer


class EnhancementEvaluator:
    """增强任务评估器"""
    
    def __init__(self, model, val_dataset, save_dir="./results/multi_task_evaluation"):
        """
        初始化增强评估器
        
        Args:
            model: 已加载的多任务模型
            val_dataset: 验证数据集
        """
        self.config = Config
        self.model = model
        self.val_dataset = val_dataset
        enhancement_save_dir = os.path.join(save_dir, 'enhancement_results')
        self.save_dir = enhancement_save_dir
        
        print("增强任务评估器已初始化")
    
    @torch.no_grad()
    def evaluate_enhancement_comprehensive(self, num_samples=20):
        """
        全面的增强任务评估
        
        Args:
            num_samples: 评估样本数量
            
        Returns:
            report: 评估报告字典
            all_results: 所有样本的详细结果
        """
        print("\n" + "="*60)
        print("多任务模型增强性能评估")
        print("="*60)
        
        self.model.eval()
        self.model.set_return_enhanced(True)
        
        # 随机选择样本
        indices = np.random.choice(len(self.val_dataset), 
                                 min(num_samples, len(self.val_dataset)), 
                                 replace=False)
        
        print(f"评估 {len(indices)} 张图像的增强质量...")
        
        # 存储所有评估结果
        all_results = []
        psnr_values = []
        ssim_values = []
        niqe_improvements = []
        contrast_improvements = []
        perceptual_scores = []
        
        for i, idx in enumerate(tqdm(indices, desc='评估增强')):
            # 获取原始图像
            image, _ = self.val_dataset[idx]
            image_tensor = image.unsqueeze(0).to(self.config.DEVICE)
            
            # 生成算法增强目标
            algorithm_enhanced = ImageEnhancer.batch_enhance(
                [image], 
                Config.ENHANCEMENT_METHOD,
                device=Config.DEVICE
            )[0]
            
            # 获取模型增强结果
            images_list = [image_tensor.squeeze(0)]
            _, model_enhanced = self.model(images_list)
            model_enhanced = model_enhanced[0]
            
            # 计算有参考指标
            psnr = self.calculate_psnr(algorithm_enhanced, model_enhanced)
            ssim = self.calculate_ssim(algorithm_enhanced, model_enhanced)
            
            # 计算无参考指标
            nique_original = self.calculate_niqe(image)
            nique_model = self.calculate_niqe(model_enhanced)
            
            # 计算图像统计特征
            stats_original = self.calculate_image_statistics(image)
            stats_model = self.calculate_image_statistics(model_enhanced)
            
            # 计算对比度改进
            contrast_improvement = self.calculate_contrast_improvement(image, model_enhanced)
            
            # 计算感知质量得分
            perceptual_score = self.calculate_perceptual_score(model_enhanced)
            
            # 收集结果
            result = {
                'idx': idx,
                'original': image.cpu(),
                'algorithm_enhanced': algorithm_enhanced.cpu(),
                'model_enhanced': model_enhanced.cpu(),
                'psnr': psnr,
                'ssim': ssim,
                'niqe_original': nique_original,
                'niqe_model': nique_model,
                'niqe_improvement': nique_original - nique_model,  # NIQE越小越好
                'contrast_improvement': contrast_improvement,
                'perceptual_score': perceptual_score,
                'brightness_change': stats_model['brightness'] - stats_original['brightness'],
                'contrast_change': stats_model['contrast'] - stats_original['contrast'],
                'entropy_change': stats_model['entropy'] - stats_original['entropy']
            }
            
            all_results.append(result)
            
            # 收集统计指标
            psnr_values.append(psnr)
            ssim_values.append(ssim)
            niqe_improvements.append(result['niqe_improvement'])
            contrast_improvements.append(contrast_improvement)
            perceptual_scores.append(perceptual_score)
        
        # 生成评估报告
        report = self._generate_enhancement_report(
            psnr_values, ssim_values, niqe_improvements, 
            contrast_improvements, perceptual_scores, all_results
        )
        
        return report, all_results
    
    def calculate_niqe(self, image_tensor):
        """
        计算简化版NIQE（无参考图像质量评估）
        
        Args:
            image_tensor: Tensor图像 [C, H, W]，值范围[0, 1]
            
        Returns:
            NIQE分数（越小越好）
        """
        # 转换为numpy数组
        if len(image_tensor.shape) == 3:
            img_np = image_tensor.permute(1, 2, 0).cpu().numpy()
        else:
            img_np = image_tensor.cpu().numpy()
        
        # 转换为0-255范围并转为灰度图
        img_np_255 = (img_np * 255).astype(np.uint8)
        
        # 如果是彩色图像，转换为灰度
        if len(img_np_255.shape) == 3:
            gray_img = cv2.cvtColor(img_np_255, cv2.COLOR_RGB2GRAY)
        else:
            gray_img = img_np_255
        
        # 调整图像大小
        h, w = gray_img.shape
        if h < 256 or w < 256:
            scale = 256 / min(h, w)
            new_h, new_w = int(h * scale), int(w * scale)
            gray_img = cv2.resize(gray_img, (new_w, new_h))
        elif h > 512 or w > 512:
            scale = 512 / max(h, w)
            new_h, new_w = int(h * scale), int(w * scale)
            gray_img = cv2.resize(gray_img, (new_w, new_w))
        
        # 简化版NIQE计算
        return self._simplified_niqe(gray_img)
    
    def _simplified_niqe(self, gray_img):
        """简化版NIQE计算（基于统计特征）"""
        # 计算均值和方差
        mean_val = np.mean(gray_img)
        var_val = np.var(gray_img)
        
        # 计算局部对比度（使用Sobel算子）
        sobel_x = cv2.Sobel(gray_img, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray_img, cv2.CV_64F, 0, 1, ksize=3)
        gradient_mag = np.sqrt(sobel_x**2 + sobel_y**2)
        
        # 计算梯度幅度的统计
        gradient_mean = np.mean(gradient_mag)
        
        # 计算信息熵
        hist = cv2.calcHist([gray_img], [0], None, [256], [0, 256])
        hist = hist / hist.sum()
        entropy = -np.sum(hist * np.log2(hist + 1e-10))
        
        # 组合特征计算质量分数
        quality_score = (
            0.3 * (1.0 - abs(mean_val - 128) / 128) +
            0.3 * min(var_val / 5000, 1.0) +
            0.2 * min(gradient_mean / 50, 1.0) +
            0.2 * min(entropy / 7.5, 1.0)
        )
        
        # 转换为类似NIQE的分数（越高表示质量越差）
        niqe_score = 10 * (1.0 - quality_score)
        
        return float(niqe_score)
    
    def calculate_image_statistics(self, image_tensor):
        """计算图像统计特征"""
        # 转换为numpy数组
        img_np = image_tensor.permute(1, 2, 0).cpu().numpy()
        img_np_255 = (img_np * 255).astype(np.uint8)
        
        # 转换为灰度图
        if len(img_np_255.shape) == 3:
            gray_img = cv2.cvtColor(img_np_255, cv2.COLOR_RGB2GRAY)
        else:
            gray_img = img_np_255
        
        # 计算亮度（均值）
        brightness = np.mean(gray_img)
        
        # 计算对比度（标准差）
        contrast = np.std(gray_img)
        
        # 计算信息熵
        hist = cv2.calcHist([gray_img], [0], None, [256], [0, 256])
        hist = hist / hist.sum()
        entropy = -np.sum(hist * np.log2(hist + 1e-10))
        
        return {
            'brightness': float(brightness),
            'contrast': float(contrast),
            'entropy': float(entropy)
        }
    
    def calculate_contrast_improvement(self, original, enhanced):
        """计算对比度改进"""
        # 计算原始图像对比度
        stats_orig = self.calculate_image_statistics(original)
        contrast_orig = stats_orig['contrast']
        
        # 计算增强图像对比度
        stats_enh = self.calculate_image_statistics(enhanced)
        contrast_enh = stats_enh['contrast']
        
        # 计算改进率
        if contrast_orig > 0:
            improvement = (contrast_enh - contrast_orig) / contrast_orig
        else:
            improvement = 0.0
        
        return float(improvement)
    
    def calculate_perceptual_score(self, image_tensor):
        """计算感知质量得分"""
        # 计算NIQE（转换为正向指标）
        niqe = self.calculate_niqe(image_tensor)
        niqe_score = max(0, 10 - niqe)  # NIQE越小越好
        
        # 计算图像统计
        stats = self.calculate_image_statistics(image_tensor)
        
        # 计算各项分数
        brightness_score = 1.0 - abs(stats['brightness'] - 128) / 128
        contrast_score = min(stats['contrast'] / 60, 1.0)
        entropy_score = min(stats['entropy'] / 7.5, 1.0)
        
        # 综合得分
        perceptual_score = (
            0.4 * brightness_score +
            0.4 * contrast_score +
            0.2 * entropy_score
        ) * 10  # 转换为0-10分
        
        return float(perceptual_score)
    
    def calculate_psnr(self, img1, img2):
        """计算PSNR"""
        mse = torch.mean((img1 - img2) ** 2)
        if mse == 0:
            return float('inf')
        max_pixel = 1.0
        psnr = 20 * torch.log10(max_pixel / torch.sqrt(mse))
        return psnr.item()
    
    def calculate_ssim(self, img1, img2):
        """计算SSIM"""
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        
        mu1 = torch.mean(img1)
        mu2 = torch.mean(img2)
        sigma1_sq = torch.var(img1)
        sigma2_sq = torch.var(img2)
        sigma12 = torch.mean((img1 - mu1) * (img2 - mu2))
        
        ssim = ((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1 ** 2 + mu2 ** 2 + C1) * (sigma1_sq + sigma2_sq + C2))
        
        return ssim.item()
    
    def _generate_enhancement_report(self, psnr_values, ssim_values, 
                                    niqe_improvements, contrast_improvements,
                                    perceptual_scores, all_results):
        """生成增强评估报告"""
        # 计算统计信息
        report = {
            # 有参考指标
            'psnr_mean': float(np.mean(psnr_values)),
            'psnr_std': float(np.std(psnr_values)),
            'psnr_min': float(np.min(psnr_values)),
            'psnr_max': float(np.max(psnr_values)),
            
            'ssim_mean': float(np.mean(ssim_values)),
            'ssim_std': float(np.std(ssim_values)),
            'ssim_min': float(np.min(ssim_values)),
            'ssim_max': float(np.max(ssim_values)),
            
            # 无参考指标
            'niqe_improvement_mean': float(np.mean(niqe_improvements)),
            'niqe_improvement_positive': sum(1 for x in niqe_improvements if x > 0),
            'niqe_improvement_ratio': sum(1 for x in niqe_improvements if x > 0) / len(all_results),
            
            # 对比度改进
            'contrast_improvement_mean': float(np.mean(contrast_improvements)),
            'contrast_improvement_positive': sum(1 for x in contrast_improvements if x > 0),
            'contrast_improvement_ratio': sum(1 for x in contrast_improvements if x > 0) / len(all_results),
            
            # 感知质量
            'perceptual_score_mean': float(np.mean(perceptual_scores)),
            'perceptual_score_std': float(np.std(perceptual_scores)),
            
            # 样本数量
            'num_samples': len(all_results)
        }
        
        # 打印报告
        self._print_enhancement_report(report)
        
        return report
    
    def _print_enhancement_report(self, report):
        """打印增强评估报告"""
        print("\n增强性能评估结果:")
        print("-" * 50)
        print(f"有参考指标（与算法增强对比）:")
        print(f"  PSNR: {report['psnr_mean']:.2f} ± {report['psnr_std']:.2f} dB")
        print(f"  SSIM: {report['ssim_mean']:.4f} ± {report['ssim_std']:.4f}")
        print(f"  范围: PSNR [{report['psnr_min']:.2f}, {report['psnr_max']:.2f}] dB")
        print(f"       SSIM [{report['ssim_min']:.4f}, {report['ssim_max']:.4f}]")
        
        print(f"\n无参考指标:")
        print(f"  NIQE改进: {report['niqe_improvement_mean']:.2f}")
        print(f"  质量提升比例: {report['niqe_improvement_ratio']*100:.1f}% "
              f"({report['niqe_improvement_positive']}/{report['num_samples']})")
        print(f"  对比度改进: {report['contrast_improvement_mean']*100:+.1f}%")
        print(f"  对比度提升比例: {report['contrast_improvement_ratio']*100:.1f}% "
              f"({report['contrast_improvement_positive']}/{report['num_samples']})")
        print(f"  感知质量: {report['perceptual_score_mean']:.2f}/10.0 ± {report['perceptual_score_std']:.2f}")
        
        print(f"\n评估样本数: {report['num_samples']}")
        print("-" * 50)
    
    def plot_enhancement_analysis(self, all_results):
        """
        Plot enhancement performance analysis charts
        
        Args:
            all_results: All evaluation results
            save_dir: Directory to save images
        """
        save_dir=self.save_dir
        
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        print(f"\nGenerating enhancement performance analysis charts...")
        
        # Set plotting style
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")
        
        # Extract data
        psnr_values = [r['psnr'] for r in all_results]
        ssim_values = [r['ssim'] for r in all_results]
        niqe_improvements = [r['niqe_improvement'] for r in all_results]
        contrast_improvements = [r['contrast_improvement'] for r in all_results]
        perceptual_scores = [r['perceptual_score'] for r in all_results]
        
        # 1. Comprehensive metrics comparison
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # 1.1 PSNR distribution
        axes[0, 0].hist(psnr_values, bins=8, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0, 0].axvline(np.mean(psnr_values), color='red', linestyle='--', 
                          label=f'Mean: {np.mean(psnr_values):.1f} dB')
        axes[0, 0].set_xlabel('PSNR (dB)')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title('PSNR Distribution')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 1.2 SSIM distribution
        axes[0, 1].hist(ssim_values, bins=8, alpha=0.7, color='lightgreen', edgecolor='black')
        axes[0, 1].axvline(np.mean(ssim_values), color='red', linestyle='--',
                          label=f'Mean: {np.mean(ssim_values):.3f}')
        axes[0, 1].set_xlabel('SSIM')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title('SSIM Distribution')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 1.3 NIQE improvement distribution
        axes[0, 2].hist(niqe_improvements, bins=8, alpha=0.7, color='orange', edgecolor='black')
        axes[0, 2].axvline(np.mean(niqe_improvements), color='red', linestyle='--',
                          label=f'Mean: {np.mean(niqe_improvements):.2f}')
        axes[0, 2].set_xlabel('NIQE Improvement')
        axes[0, 2].set_ylabel('Frequency')
        axes[0, 2].set_title('NIQE Improvement Distribution')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
        
        # 1.4 Perceptual quality distribution
        axes[1, 0].hist(perceptual_scores, bins=8, alpha=0.7, color='gold', edgecolor='black')
        axes[1, 0].axvline(np.mean(perceptual_scores), color='red', linestyle='--',
                          label=f'Mean: {np.mean(perceptual_scores):.1f}')
        axes[1, 0].set_xlabel('Perceptual Quality Score')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Perceptual Quality Distribution')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 1.5 Contrast improvement distribution
        axes[1, 1].hist(contrast_improvements, bins=8, alpha=0.7, color='coral', edgecolor='black')
        axes[1, 1].axvline(np.mean(contrast_improvements), color='red', linestyle='--',
                          label=f'Mean: {np.mean(contrast_improvements)*100:.1f}%')
        axes[1, 1].set_xlabel('Contrast Improvement Rate')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].set_title('Contrast Improvement Distribution')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        # 1.6 PSNR vs Perceptual quality relationship
        sc = axes[1, 2].scatter(psnr_values, perceptual_scores, 
                               c=contrast_improvements, cmap='viridis', 
                               alpha=0.7, s=40)
        axes[1, 2].set_xlabel('PSNR (dB)')
        axes[1, 2].set_ylabel('Perceptual Quality Score')
        axes[1, 2].set_title('PSNR vs Perceptual Quality')
        plt.colorbar(sc, ax=axes[1, 2], label='Contrast Improvement Rate')
        axes[1, 2].grid(True, alpha=0.3)
        
        plt.suptitle('Enhancement Performance Comprehensive Analysis', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{save_dir}/enhancement_comprehensive_analysis.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Metrics comparison chart
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # 2.1 Main metrics comparison
        main_metrics = ['PSNR', 'SSIM', 'Perceptual']
        main_values = [
            np.mean(psnr_values),
            np.mean(ssim_values),
            np.mean(perceptual_scores) / 10  # Normalized to 0-1
        ]
        
        colors = ['skyblue', 'lightgreen', 'gold']
        bars1 = axes[0].bar(main_metrics, main_values, color=colors)
        axes[0].set_ylabel('Score')
        axes[0].set_title('Main Metrics Comparison')
        axes[0].set_ylim(0, max(main_values) * 1.2)
        axes[0].grid(True, alpha=0.3, axis='y')
        
        for i, (bar, value) in enumerate(zip(bars1, main_values)):
            if i == 0:
                label = f'{value:.1f} dB'
            elif i == 1:
                label = f'{value:.3f}'
            else:
                label = f'{value:.2f}'
            axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                        label, ha='center', va='bottom', fontsize=9)
        
        # 2.2 Improvement ratio chart
        improvement_labels = ['NIQE Improvement', 'Contrast Improvement']
        improvement_ratios = [
            sum(1 for x in niqe_improvements if x > 0) / len(all_results),
            sum(1 for x in contrast_improvements if x > 0) / len(all_results)
        ]
        
        x_pos = np.arange(len(improvement_labels))
        bars2 = axes[1].bar(x_pos, improvement_ratios, color=['#2ecc71', '#3498db'])
        axes[1].set_xticks(x_pos)
        axes[1].set_xticklabels(improvement_labels, rotation=15, ha='right')
        axes[1].set_ylabel('Improvement Ratio')
        axes[1].set_title('Quality Improvement Ratio')
        axes[1].set_ylim(0, 1.0)
        axes[1].grid(True, alpha=0.3, axis='y')
        
        for bar, ratio in zip(bars2, improvement_ratios):
            axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                        f'{ratio*100:.1f}%', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(f'{save_dir}/enhancement_metrics_comparison.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Radar chart for overall performance
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, polar=True)
        
        # Define metrics
        metrics = ['PSNR', 'SSIM', 'Perceptual', 'NIQE Imp.', 'Contrast Imp.']
        num_metrics = len(metrics)
        
        # Calculate normalized scores (0-1)
        psnr_norm = np.clip(np.mean(psnr_values) / 50, 0, 1)  # Assume max PSNR 50dB
        ssim_norm = np.mean(ssim_values)  # Already 0-1 range
        perceptual_norm = np.mean(perceptual_scores) / 10  # Normalize to 0-1
        niqe_norm = np.clip((np.mean([r['niqe_original'] for r in all_results]) - 
                            np.mean([r['niqe_model'] for r in all_results])) / 5, 0, 1)
        contrast_norm = np.clip((np.mean(contrast_improvements) + 0.5) / 1.0, 0, 1)
        
        values = [psnr_norm, ssim_norm, perceptual_norm, niqe_norm, contrast_norm]
        values.append(values[0])  # Close the radar chart
        
        # Calculate angles
        angles = np.linspace(0, 2 * np.pi, num_metrics, endpoint=False).tolist()
        angles.append(angles[0])
        
        # Plot radar chart
        ax.plot(angles, values, 'o-', linewidth=2, color='#e74c3c')
        ax.fill(angles, values, alpha=0.25, color='#e74c3c')
        
        # Set ticks
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics, fontsize=10)
        ax.set_ylim(0, 1.0)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=8)
        
        ax.set_title('Enhancement Performance Radar Chart (Normalized)', 
                    fontsize=12, fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig(f'{save_dir}/enhancement_radar_chart.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Enhancement analysis charts saved to: {save_dir}")
    
    def visualize_enhancement_comparisons(self, all_results, num_samples=5, 
                                         ):
        """
        Visualize enhancement comparison results
        
        Args:
            all_results: All evaluation results
            num_samples: Number of samples to visualize
            save_dir: Directory to save images
        """
        save_dir=self.save_dir
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        print(f"\nGenerating enhancement comparison visualizations...")
        
        # Select first few samples
        samples = all_results[:min(num_samples, len(all_results))]
        
        for i, result in enumerate(samples):
            idx = result['idx']
            
            # Prepare images
            original = result['original']
            algorithm = result['algorithm_enhanced']
            model = result['model_enhanced']
            
            # Convert to numpy for display
            original_np = original.permute(1, 2, 0).numpy()
            algorithm_np = algorithm.permute(1, 2, 0).numpy()
            model_np = model.permute(1, 2, 0).numpy()
            
            # Create comparison figure
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            # Original image
            axes[0].imshow(original_np)
            axes[0].set_title(f'Original Image\nID: {idx}', fontsize=12)
            axes[0].axis('off')
            
            # Algorithm enhanced
            axes[1].imshow(algorithm_np)
            axes[1].set_title('Algorithm Enhanced\n(Reference)', fontsize=12)
            axes[1].axis('off')
            
            # Model enhanced
            axes[2].imshow(model_np)
            axes[2].set_title(f'Model Enhanced\nPSNR: {result["psnr"]:.1f}dB | SSIM: {result["ssim"]:.3f}', 
                           fontsize=12)
            axes[2].axis('off')
            
            plt.tight_layout()
            
            # Save image
            save_path = f'{save_dir}/enhancement_comparison_{idx}.png'
            plt.savefig(save_path, dpi=200, bbox_inches='tight')
            plt.close()
        
        print(f"Enhancement comparison images saved to: {save_dir}")


class MultiTaskEvaluator:
    """Multi-task Model Evaluator"""
    
    def __init__(self, model_path, save_dir="./results/multi_task_evaluation"):
        self.config = Config
        self.save_dir = save_dir
        
        # Load multi-task model
        print("Loading multi-task model...")
        self.model = self.load_multi_task_model(model_path)
        
        # Create validation dataset
        self.val_dataset = TrashCanDataset(
            annotation_file=self.config.VAL_JSON,
            img_dir=self.config.VAL_IMG_DIR,
            transforms=get_transform(train=False),
            training=False
        )
        
        
        self.val_loader = torch.utils.data.DataLoader(
            self.val_dataset,
            batch_size=1,  # Evaluate image by image for enhancement processing
            shuffle=False,
            num_workers=self.config.NUM_WORKERS,
            collate_fn=self.collate_fn  # 使用定义的普通函数
        )
        
        # Create enhancement evaluator
        self.enhancement_evaluator = EnhancementEvaluator(self.model, self.val_dataset, save_dir=self.save_dir)
        
        print(f"Multi-task evaluator initialized, validation set size: {len(self.val_dataset)}")
        
    @staticmethod
    def collate_fn(x):
        """Collate function for multi-task evaluation data loader"""
        return tuple(zip(*x))
    
    def load_multi_task_model(self, model_path):
        """Load multi-task model"""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file does not exist: {model_path}")
        
        # Create multi-task model structure
        model = create_multi_task_model(
            use_simple_enhancement=Config.USE_SIMPLE_ENHANCEMENT_HEAD
        )
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=Config.DEVICE, weights_only=False)
        
        # Load state dict
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        model.to(Config.DEVICE)
        model.eval()
        model.set_return_enhanced(True)  # Set to return enhanced images
        
        print(f"Multi-task model loaded from {model_path}")
        
        # Print model info
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Model parameters: Total {total_params:,} / Trainable {trainable_params:,}")
        
        return model
    
    @torch.no_grad()
    def evaluate_detection(self, confidence_threshold=0.5):
        """Evaluate detection performance - identical to evaluate.py"""
        print("\n" + "="*60)
        print("Multi-task Model Detection Performance Evaluation")
        print("="*60)
        
        self.model.eval()
        
        # Store all predictions for mAP calculation
        all_predictions = []
        all_targets = []
        
        # Store COCO format predictions
        coco_predictions = []
        
        print("Starting model evaluation...")
        
        for batch_idx, (images, targets) in enumerate(tqdm(self.val_loader, desc='Evaluating')):
            # Move to device
            images = [img.to(self.config.DEVICE) for img in images]
            
            # Forward pass (get detection results and enhanced images)
            detections, enhanced_images = self.model(images)
            
            # Process predictions for each image
            for i, (detection, target) in enumerate(zip(detections, targets)):
                img_id = target['image_id'].item()
                
                # Filter low confidence predictions
                keep_indices = detection['scores'] > confidence_threshold
                boxes = detection['boxes'][keep_indices].cpu().numpy()
                scores = detection['scores'][keep_indices].cpu().numpy()
                labels = detection['labels'][keep_indices].cpu().numpy()
                
                # Convert to COCO format
                for box, score, label in zip(boxes, scores, labels):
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
        
        # Calculate COCO metrics using pycocotools - identical to evaluate.py
        coco_metrics = self.compute_coco_metrics(coco_predictions)
        
        # Calculate mAP using custom function - identical to evaluate.py
        custom_mAP, ap_per_class = compute_mAP(
            all_predictions, all_targets, self.config.CLASS_NAMES
        )
        
        # Print results using the same format as evaluate.py
        self.print_results(coco_metrics, custom_mAP, ap_per_class)
        
        return coco_metrics, custom_mAP, ap_per_class
    
    def compute_coco_metrics(self, predictions):
        """Calculate metrics using COCO API - identical to evaluate.py"""
        if len(predictions) == 0:
            print("Warning: No predictions found, returning zero metrics")
            return {
                'AP': 0.0, 'AP50': 0.0, 'AP75': 0.0,
                'AP_small': 0.0, 'AP_medium': 0.0, 'AP_large': 0.0
            }
        
        # Load COCO annotations
        coco_gt = COCO(self.config.VAL_JSON)
        
        # Save predictions as JSON file
        temp_pred_file = 'temp_multi_task_predictions.json'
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
        """Print evaluation results - identical to evaluate.py"""
        print("\n" + "="*60)
        print("Multi-task Model Detection Evaluation Results")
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
    
    def evaluate_enhancement(self, num_samples=20):
        """
        Evaluate enhancement task performance
        
        Args:
            num_samples: Number of samples to evaluate
            
        Returns:
            report: Evaluation report
            all_results: Detailed results
        """
        print("\n" + "="*60)
        print("Starting Enhancement Task Evaluation")
        print("="*60)
        
        # Use enhancement evaluator for evaluation
        report, all_results = self.enhancement_evaluator.evaluate_enhancement_comprehensive(
            num_samples=num_samples
        )
        
        # Generate analysis charts
        self.enhancement_evaluator.plot_enhancement_analysis(all_results)
        
        # Visualize comparison images
        self.enhancement_evaluator.visualize_enhancement_comparisons(all_results, num_samples=3)
        
        return report, all_results
    
    def plot_evaluation_metrics(self, coco_metrics, custom_mAP, ap_per_class, save_dir='./detect_results'):
        """
        Plot evaluation metrics analysis charts - identical to evaluate.py
        
        Args:
            coco_metrics: COCO evaluation metrics dictionary
            custom_mAP: custom mAP value
            ap_per_class: AP value for each class
            save_dir: directory to save images
        """
        # 注意：这个函数应该与evaluate.py中的plot_evaluation_metrics完全一致
        # 包括图表标题、样式、保存路径等
        
        # Create save directory
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        # Set plotting style
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")
        
        # 1. COCO main metrics bar chart
        self._plot_coco_main_metrics(coco_metrics, save_dir)
        
        # 2. AP per class bar chart
        self._plot_per_class_ap(ap_per_class, save_dir)
        
        # 3. COCO metrics radar chart
        self._plot_coco_radar_chart(coco_metrics, save_dir)
        
        # 4. Comparison chart: COCO AP vs custom mAP
        self._plot_comparison_chart(coco_metrics, custom_mAP, save_dir)
        
        # 5. Detailed COCO metrics table chart
        self._plot_detailed_metrics_table(coco_metrics, custom_mAP, ap_per_class, save_dir)
        
        # 6. 添加综合报告图（这是evaluate.py中有的）
        self._create_comprehensive_report(coco_metrics, custom_mAP, ap_per_class, save_dir)
        
        print(f"\n所有检测分析图表已保存到: {save_dir}")
    
    def _plot_coco_main_metrics(self, coco_metrics, save_dir):
        """Plot COCO main metrics bar chart - 与evaluate.py完全一致"""
        fig, ax = plt.subplots(figsize=(12, 6))
        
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
        
        # 关键修改：去掉"Multi-task Model"前缀，与evaluate.py一致
        ax.set_title('COCO Main Evaluation Metrics', fontsize=14, fontweight='bold', pad=20)
        ax.set_ylabel('Precision Value', fontsize=12)
        ax.set_ylim(0, 1.0)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(f'{save_dir}/coco_main_metrics.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_per_class_ap(self, ap_per_class, save_dir):
        """Plot AP per class bar chart - 与evaluate.py完全一致"""
        # Filter out classes with AP = 0
        valid_indices = [i for i, ap in enumerate(ap_per_class) 
                        if ap > 0 and i < len(self.config.CLASS_NAMES)]
        
        if not valid_indices:
            print("Warning: No valid classes with AP > 0")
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
        # 关键修改：去掉"Multi-task Model"前缀
        ax.set_title('Detection Performance per Class', fontsize=14, fontweight='bold', pad=20)
        ax.set_xlim(0, 1.0)
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        plt.savefig(f'{save_dir}/per_class_ap.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_coco_radar_chart(self, coco_metrics, save_dir):
        """Plot COCO metrics radar chart - 与evaluate.py完全一致"""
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
        
        # 关键修改：去掉"Multi-task Model"前缀
        ax.set_title('COCO Evaluation Metrics Radar Chart', fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig(f'{save_dir}/coco_radar_chart.png', dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_comparison_chart(self, coco_metrics, custom_mAP, save_dir):
        """Plot comparison chart - 与evaluate.py完全一致"""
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
    
    def _plot_detailed_metrics_table(self, coco_metrics, custom_mAP, ap_per_class, save_dir):
        """Plot detailed metrics table chart - 与evaluate.py完全一致"""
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
        
        # 关键修改：去掉"Multi-task Model"前缀
        plt.title('Detailed Evaluation Metrics Summary', fontsize=16, fontweight='bold', pad=20)
        plt.savefig(f'{save_dir}/detailed_metrics_table.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_comprehensive_report(self, coco_metrics, custom_mAP, ap_per_class, save_dir):
        """Create comprehensive report chart (single page summary) - 与evaluate.py完全一致"""
        fig = plt.figure(figsize=(16, 12))
        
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

    # 添加visualize_results函数（与evaluate.py完全一致）
    def visualize_results(self, num_images=5, confidence_threshold=0.5):
        """Visualize prediction results - 适配多任务模型"""
        self.model.eval()
        self.model.set_return_enhanced(False)  # 只返回检测结果
        
        print(f"\n随机选择 {num_images} 张图像进行可视化...")
        
        # Randomly select images
        indices = np.random.choice(len(self.val_dataset), num_images, replace=False)
        
        for idx in indices:
            # Get image and annotations
            image, target = self.val_dataset[idx]
            
            # 关键修改：多任务模型需要图像列表而不是带批次维度的张量
            # 去掉unsqueeze(0)，直接传递原始图像
            image_tensor = image.to(self.config.DEVICE)
            
            # Predict - 多任务模型期望接收图像列表
            with torch.no_grad():
                # 将图像放入列表中传递
                images_list = [image_tensor]
                outputs = self.model(images_list)
                
                # 多任务模型返回的是检测结果列表
                output = outputs[0] if isinstance(outputs, list) else outputs
            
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

    # 添加plot_performance_summary函数（与evaluate.py完全一致）
    def plot_performance_summary(self, coco_metrics, custom_mAP, ap_per_class):
        """Generate comprehensive performance analysis report chart - 与evaluate.py完全一致"""
        # This function integrates all plotting functions
        # and displays all results in a single chart
        save_dir=self.save_dir
        detection_save_dir = os.path.join(save_dir, 'detect_results')
        
        # Plot all analysis charts
        self.plot_evaluation_metrics(coco_metrics, custom_mAP, ap_per_class, detection_save_dir)
        
        # Create comprehensive report chart
        self._create_comprehensive_report(coco_metrics, custom_mAP, ap_per_class, detection_save_dir)
        
        return coco_metrics, custom_mAP, ap_per_class
    


def main(model_path=None, save_dir="./results/multi_task_evaluation"):
    """Main evaluation function for multi-task model"""
    # Model path
    if model_path is None:
        model_path = Config.MULTI_TASK_BEST_MODEL_PATH
    
    if not os.path.exists(model_path):
        print(f"Multi-task model file {model_path} does not exist")
        print("Please train the multi-task model first: python multi_task_trainer.py")
        return
    
    # Create evaluator
    evaluator = MultiTaskEvaluator(model_path, save_dir=save_dir)
    
    # 1. Evaluate detection performance (identical to evaluate.py)
    print("\n" + "="*60)
    print("STEP 1: Evaluating Detection Performance")
    print("="*60)
    coco_metrics, custom_mAP, ap_per_class = evaluator.evaluate_detection(
        confidence_threshold=0.5
    )
    
    # 2. Generate detection analysis charts (identical to evaluate.py)
    print("\n" + "="*60)
    print("STEP 2: Generating Detection Analysis Charts")
    print("="*60)
    # 注意：现在与evaluate.py完全一致，包括图表内容和保存目录
    evaluator.plot_evaluation_metrics(coco_metrics, custom_mAP, ap_per_class)
    
    # 3. Visualize detection results (identical to evaluate.py)
    print("\n" + "="*60)
    print("STEP 3: Visualizing Detection Results")
    print("="*60)
    evaluator.visualize_results(num_images=3, confidence_threshold=0.5)
    
    # 4. Generate comprehensive report (identical to evaluate.py)
    print("\n" + "="*60)
    print("STEP 4: Generating Comprehensive Report")
    print("="*60)
    evaluator.plot_performance_summary(coco_metrics, custom_mAP, ap_per_class)
    
    # 5. Evaluate enhancement performance (specific to multi-task model)
    print("\n" + "="*60)
    print("STEP 5: Evaluating Enhancement Performance")
    print("="*60)
    enhancement_report, enhancement_results = evaluator.evaluate_enhancement(
        num_samples=20
    )
    
    # 6. Print comprehensive summary
    print("\n" + "="*80)
    print("MULTI-TASK MODEL COMPREHENSIVE EVALUATION SUMMARY")
    print("="*80)
    
    print("\nDETECTION PERFORMANCE (与纯检测模型相同流程):")
    print("-" * 50)
    print(f"COCO Metrics:")
    print(f"  AP @ [0.5:0.95]: {coco_metrics['AP']:.4f}")
    print(f"  AP @ 0.5 (IoU=0.5): {coco_metrics['AP50']:.4f}")
    print(f"  AP @ 0.75 (IoU=0.75): {coco_metrics['AP75']:.4f}")
    print(f"  AP small: {coco_metrics['AP_small']:.4f}")
    print(f"  AP medium: {coco_metrics['AP_medium']:.4f}")
    print(f"  AP large: {coco_metrics['AP_large']:.4f}")
    print(f"\nCustom mAP: {custom_mAP:.4f}")
    
    print("\nENHANCEMENT PERFORMANCE (多任务特有):")
    print("-" * 50)
    print(f"Reference-based Metrics (vs Algorithm Enhancement):")
    print(f"  PSNR: {enhancement_report['psnr_mean']:.2f} ± {enhancement_report['psnr_std']:.2f} dB")
    print(f"  SSIM: {enhancement_report['ssim_mean']:.4f} ± {enhancement_report['ssim_std']:.4f}")
    
    print(f"\nNo-reference Metrics:")
    print(f"  NIQE Improvement: {enhancement_report['niqe_improvement_mean']:.2f}")
    print(f"  Quality Improvement Ratio: {enhancement_report['niqe_improvement_ratio']*100:.1f}%")
    print(f"  Contrast Improvement: {enhancement_report['contrast_improvement_mean']*100:+.1f}%")
    print(f"  Perceptual Quality Score: {enhancement_report['perceptual_score_mean']:.2f}/10.0")
    
    print("\nEVALUATION COMPLETED:")
    print("-" * 50)
    print(f"✓ 检测评估: 与纯检测模型相同流程完成")
    print(f"✓ 检测分析图: 保存到 ./detect_results/ (6种图表)")
    print(f"✓ 增强评估: 多任务特有评估完成")
    print(f"✓ 增强分析图: 保存到 ./enhance_results/")
    
    print("\n" + "="*80)
    print(f"所有评估结果:")
    print(f"- 检测结果: ./detect_results/ (与纯检测模型一致)")
    print(f"- 增强结果: ./enhance_results/ (多任务特有)")
    print("="*80)
    print("\n多任务模型评估完成！")

if __name__ == "__main__":
    main()