# utils/experiment.py
"""实验管理工具 - 专业的实验追踪和比较"""
import json
import yaml
import shutil
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime
from .logging import get_logger
from .config_loader import ConfigManager

logger = get_logger(__name__)

class ExperimentManager:
    """实验管理器 - 负责实验的创建、追踪和比较"""
    
    def __init__(self, base_dir: str = "experiments"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(exist_ok=True)
        self.current_experiment = None
    
    def create_experiment(self, config: Dict[str, Any], 
                         experiment_type: str = "train",  # train 或 eval
                         experiment_name: str = None,
                         version: str = None) -> Path:
        """创建新的实验目录
        
        Args:
            config: 实验配置
            experiment_type: 实验类型 'train' 或 'eval'
            experiment_name: 实验名称
            version: 版本号
        """
        if experiment_name is None:
            experiment_name = config.get('experiment', {}).get('name', 'unnamed_experiment')
        if version is None:
            version = config.get('experiment', {}).get('version', 'v1.0')
        
        # 创建实验目录结构: experiments/{name}/{type}/{version_timestamp}
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_dir = self.base_dir / experiment_name / experiment_type / f"{version}_{timestamp}"
        exp_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建必要的子目录（取消logs目录）
        (exp_dir / 'checkpoints').mkdir(exist_ok=True)
        (exp_dir / 'visualizations').mkdir(exist_ok=True)
        (exp_dir / 'configs').mkdir(exist_ok=True)
        
        # 对于评估实验，创建evaluations目录
        if experiment_type == 'eval':
            (exp_dir / 'evaluations').mkdir(exist_ok=True)
        
        # 保存实验配置
        config_path = exp_dir / 'configs' / 'experiment_config.yaml'
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
        
        # 保存实验元数据
        metadata = {
            'experiment_name': experiment_name,
            'experiment_type': experiment_type,
            'version': version,
            'created_time': datetime.now().isoformat(),
            'config_file': str(config_path.relative_to(exp_dir)),
            'status': 'created'
        }
        
        metadata_path = exp_dir / 'experiment_metadata.json'
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2)
        
        self.current_experiment = exp_dir
        logger.info(f"✅ 创建{experiment_type}实验: {exp_dir}")
        logger.info(f"   名称: {experiment_name}, 版本: {version}, 类型: {experiment_type}")
        
        return exp_dir
    
    def get_experiment_info(self, exp_dir: Path) -> Dict[str, Any]:
        """获取实验信息"""
        metadata_path = exp_dir / 'experiment_metadata.json'
        if metadata_path.exists():
            with open(metadata_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}
    
    def list_experiments(self, experiment_name: str = None, 
                        experiment_type: str = None) -> List[Dict[str, Any]]:
        """列出所有实验"""
        experiments = []
        
        # 构建搜索模式
        if experiment_name and experiment_type:
            pattern = f"{experiment_name}/{experiment_type}/*"
        elif experiment_name:
            pattern = f"{experiment_name}/*/*"
        elif experiment_type:
            pattern = f"*/{experiment_type}/*"
        else:
            pattern = "*/*/*"
        
        for exp_path in self.base_dir.glob(pattern):
            if exp_path.is_dir() and (exp_path / 'experiment_metadata.json').exists():
                info = self.get_experiment_info(exp_path)
                info['path'] = str(exp_path)
                info['name'] = exp_path.parent.parent.name
                info['type'] = exp_path.parent.name
                info['version_time'] = exp_path.name
                experiments.append(info)
        
        # 按创建时间排序
        experiments.sort(key=lambda x: x.get('created_time', ''), reverse=True)
        return experiments
    
    def get_latest_experiment(self, experiment_name: str, experiment_type: str = "train") -> Optional[Path]:
        """获取指定实验的最新版本"""
        experiments = self.list_experiments(experiment_name, experiment_type)
        if experiments:
            return Path(experiments[0]['path'])
        return None
    
    def save_training_result(self, exp_dir: Path, epoch: int, 
                           train_stats: Dict[str, Any], 
                           val_stats: Dict[str, Any]):
        """保存训练结果"""
        result_path = exp_dir / 'training_results.json'
        
        if result_path.exists():
            with open(result_path, 'r', encoding='utf-8') as f:
                results = json.load(f)
        else:
            results = {}
        
        epoch_key = f"epoch_{epoch:03d}"
        results[epoch_key] = {
            'train': train_stats,
            'validation': val_stats,
            'timestamp': datetime.now().isoformat()
        }
        
        with open(result_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
    
    def save_evaluation_result(self, exp_dir: Path, eval_type: str, 
                             results: Dict[str, Any], eval_config: Dict[str, Any] = None):
        """保存评估结果"""
        eval_dir = exp_dir / 'evaluations'
        eval_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_file = eval_dir / f"{eval_type}_evaluation_{timestamp}.json"
        
        result_data = {
            'evaluation_type': eval_type,
            'timestamp': datetime.now().isoformat(),
            'results': results
        }
        
        if eval_config:
            result_data['config'] = eval_config
        
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(result_data, f, indent=2)
        
        logger.info(f"✅ 保存评估结果: {result_file}")
        return result_file
    
    def get_best_checkpoint(self, exp_dir: Path, metric: str = 'val_total_loss', 
                          mode: str = 'min') -> Optional[Path]:
        """获取最佳模型检查点"""
        checkpoints_dir = exp_dir / 'checkpoints'
        if not checkpoints_dir.exists():
            return None
        
        best_checkpoint = None
        best_value = float('inf') if mode == 'min' else -float('inf')
        
        for checkpoint_file in checkpoints_dir.glob('*.pth'):
            try:
                # 这里需要实际加载检查点来获取指标值
                # 简化版本：假设文件名包含指标信息
                if 'best' in checkpoint_file.stem:
                    return checkpoint_file
            except:
                continue
        
        return best_checkpoint

class ExperimentComparator:
    """实验比较器 - 比较不同实验的结果"""
    
    def __init__(self, base_dir: str = "experiments"):
        self.base_dir = Path(base_dir)
        self.manager = ExperimentManager(base_dir)
    
    def compare_training_curves(self, experiment_names: List[str], 
                              metric: str = 'val_total_loss') -> Dict[str, Any]:
        """比较训练曲线"""
        comparisons = {}
        
        for exp_name in experiment_names:
            experiments = self.manager.list_experiments(exp_name, 'train')
            if not experiments:
                logger.warning(f"未找到训练实验: {exp_name}")
                continue
            
            # 取最新版本
            latest_exp = experiments[0]
            exp_dir = Path(latest_exp['path'])
            
            # 加载训练结果
            results_path = exp_dir / 'training_results.json'
            if results_path.exists():
                with open(results_path, 'r', encoding='utf-8') as f:
                    training_data = json.load(f)
                
                # 提取指标数据
                metric_data = []
                for epoch_key, epoch_data in sorted(training_data.items()):
                    if metric in epoch_data['validation']:
                        metric_data.append(epoch_data['validation'][metric])
                    elif metric in epoch_data['train']:
                        metric_data.append(epoch_data['train'][metric])
                
                comparisons[exp_name] = {
                    'metric_data': metric_data,
                    'latest_value': metric_data[-1] if metric_data else None,
                    'best_value': min(metric_data) if metric_data else None,
                    'config': self.manager.get_experiment_info(exp_dir)
                }
        
        return comparisons
    
    def compare_evaluations(self, experiment_names: List[str], 
                          eval_type: str = 'detection') -> Dict[str, Any]:
        """比较评估结果"""
        comparisons = {}
        
        for exp_name in experiment_names:
            experiments = self.manager.list_experiments(exp_name, 'eval')
            if not experiments:
                continue
            
            # 取最新版本
            latest_exp = experiments[0]
            exp_dir = Path(latest_exp['path'])
            
            # 查找最新的评估结果
            eval_dir = exp_dir / 'evaluations'
            eval_files = list(eval_dir.glob(f"{eval_type}_evaluation_*.json"))
            if not eval_files:
                continue
            
            # 取最新的评估文件
            latest_eval = max(eval_files, key=lambda x: x.stat().st_mtime)
            with open(latest_eval, 'r', encoding='utf-8') as f:
                eval_data = json.load(f)
            
            comparisons[exp_name] = {
                'results': eval_data['results'],
                'timestamp': eval_data['timestamp'],
                'config': self.manager.get_experiment_info(exp_dir)
            }
        
        return comparisons
    
    def generate_comparison_report(self, experiment_names: List[str], 
                                 output_dir: Path) -> Path:
        """生成比较报告"""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 比较训练结果
        training_comparison = self.compare_training_curves(experiment_names)
        
        # 比较评估结果
        detection_comparison = self.compare_evaluations(experiment_names, 'detection')
        enhancement_comparison = self.compare_evaluations(experiment_names, 'enhancement')
        
        report = {
            'generated_time': datetime.now().isoformat(),
            'compared_experiments': experiment_names,
            'training_comparison': training_comparison,
            'detection_comparison': detection_comparison,
            'enhancement_comparison': enhancement_comparison,
            'summary': self._generate_summary(training_comparison, detection_comparison, enhancement_comparison)
        }
        
        report_path = output_dir / 'experiment_comparison_report.json'
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2)
        
        # 生成简化的文本报告
        text_report = self._generate_text_report(report)
        text_report_path = output_dir / 'experiment_comparison_summary.txt'
        with open(text_report_path, 'w', encoding='utf-8') as f:
            f.write(text_report)
        
        logger.info(f"✅ 生成实验比较报告: {report_path}")
        logger.info(f"✅ 生成文本摘要: {text_report_path}")
        
        return report_path
    
    def _generate_summary(self, training_comp, detection_comp, enhancement_comp):
        """生成比较摘要"""
        summary = {}
        
        # 训练摘要
        if training_comp:
            best_training = min(training_comp.items(), 
                              key=lambda x: x[1]['best_value'] if x[1]['best_value'] else float('inf'))
            summary['best_training'] = {
                'experiment': best_training[0],
                'best_loss': best_training[1]['best_value']
            }
        
        # 检测摘要
        if detection_comp:
            best_detection = max(detection_comp.items(),
                               key=lambda x: x[1]['results'].get('precision', 0))
            summary['best_detection'] = {
                'experiment': best_detection[0],
                'precision': best_detection[1]['results'].get('precision', 0)
            }
        
        # 增强摘要
        if enhancement_comp:
            best_enhancement = max(enhancement_comp.items(),
                                 key=lambda x: x[1]['results'].get('psnr_mean', 0))
            summary['best_enhancement'] = {
                'experiment': best_enhancement[0],
                'psnr': best_enhancement[1]['results'].get('psnr_mean', 0)
            }
        
        return summary
    
    def _generate_text_report(self, report: Dict[str, Any]) -> str:
        """生成文本格式的报告"""
        lines = []
        lines.append("=" * 60)
        lines.append("           实验比较报告")
        lines.append("=" * 60)
        lines.append(f"生成时间: {report['generated_time']}")
        lines.append(f"比较实验: {', '.join(report['compared_experiments'])}")
        lines.append("")
        
        # 训练比较
        lines.append("训练结果比较:")
        lines.append("-" * 30)
        for exp_name, data in report['training_comparison'].items():
            lines.append(f"{exp_name}: 最佳损失 = {data['best_value']:.4f}")
        lines.append("")
        
        # 检测比较
        lines.append("检测结果比较:")
        lines.append("-" * 30)
        for exp_name, data in report['detection_comparison'].items():
            results = data['results']
            lines.append(f"{exp_name}: Precision = {results.get('precision', 0):.3f}, "
                        f"Recall = {results.get('recall', 0):.3f}")
        lines.append("")
        
        # 增强比较
        lines.append("增强结果比较:")
        lines.append("-" * 30)
        for exp_name, data in report['enhancement_comparison'].items():
            results = data['results']
            lines.append(f"{exp_name}: PSNR = {results.get('psnr_mean', 0):.2f}, "
                        f"SSIM = {results.get('ssim_mean', 0):.3f}")
        lines.append("")
        
        # 总结
        lines.append("性能总结:")
        lines.append("-" * 30)
        summary = report['summary']
        if 'best_training' in summary:
            lines.append(f"最佳训练: {summary['best_training']['experiment']} "
                        f"(损失: {summary['best_training']['best_loss']:.4f})")
        if 'best_detection' in summary:
            lines.append(f"最佳检测: {summary['best_detection']['experiment']} "
                        f"(Precision: {summary['best_detection']['precision']:.3f})")
        if 'best_enhancement' in summary:
            lines.append(f"最佳增强: {summary['best_enhancement']['experiment']} "
                        f"(PSNR: {summary['best_enhancement']['psnr']:.2f})")
        
        lines.append("=" * 60)
        
        return "\n".join(lines)