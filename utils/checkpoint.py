# utils/checkpoint.py
"""模型检查点和导出工具"""
import torch
import json
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime
from .logging import get_logger

logger = get_logger(__name__)

class CheckpointManager:
    """检查点管理器 - 统一的模型保存和加载"""
    
    def __init__(self, checkpoint_dir: Path):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    def save_checkpoint(self, model, optimizer, epoch: int, 
                       train_stats: Dict[str, Any] = None,
                       val_stats: Dict[str, Any] = None,
                       is_best: bool = False,
                       additional_info: Dict[str, Any] = None) -> Path:
        """保存模型检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'timestamp': datetime.now().isoformat(),
            'is_best': is_best
        }
        
        if train_stats:
            checkpoint['train_stats'] = train_stats
        if val_stats:
            checkpoint['val_stats'] = val_stats
        if additional_info:
            checkpoint['additional_info'] = additional_info
        
        # 生成文件名
        if is_best:
            filename = "best_model.pth"
        else:
            filename = f"checkpoint_epoch_{epoch:03d}.pth"
        
        checkpoint_path = self.checkpoint_dir / filename
        torch.save(checkpoint, checkpoint_path)
        
        logger.info(f"✅ 保存检查点: {checkpoint_path} (epoch {epoch})")
        return checkpoint_path
    
    def load_checkpoint(self, checkpoint_path: Path, model, optimizer=None, 
                       device: torch.device = None) -> Dict[str, Any]:
        """加载模型检查点"""
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        # 加载模型状态
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # 加载优化器状态
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        logger.info(f"✅ 加载检查点: {checkpoint_path}")
        logger.info(f"    epoch: {checkpoint['epoch']}, best: {checkpoint.get('is_best', False)}")
        
        return checkpoint
    
    def get_latest_checkpoint(self) -> Optional[Path]:
        """获取最新的检查点"""
        checkpoint_files = list(self.checkpoint_dir.glob("checkpoint_epoch_*.pth"))
        if not checkpoint_files:
            return None
        
        # 按epoch编号排序
        checkpoint_files.sort(key=lambda x: int(x.stem.split('_')[-1]))
        return checkpoint_files[-1]
    
    def get_best_checkpoint(self) -> Optional[Path]:
        """获取最佳检查点"""
        best_path = self.checkpoint_dir / "best_model.pth"
        return best_path if best_path.exists() else None
    
    def export_model(self, model, export_dir: Path, format: str = "pytorch",
                    model_name: str = "multitask_model") -> Path:
        """导出模型为不同格式"""
        export_dir.mkdir(parents=True, exist_ok=True)
        
        if format == "pytorch":
            # 导出为PyTorch格式
            export_path = export_dir / f"{model_name}.pth"
            torch.save(model.state_dict(), export_path)
        
        elif format == "torchscript":
            # 导出为TorchScript（需要示例输入）
            try:
                example_input = torch.randn(1, 3, 640, 640)
                traced_script = torch.jit.trace(model, example_input)
                export_path = export_dir / f"{model_name}.pt"
                traced_script.save(export_path)
            except Exception as e:
                logger.warning(f"TorchScript导出失败: {e}")
                return None
        
        else:
            logger.error(f"不支持的导出格式: {format}")
            return None
        
        # 保存导出信息
        export_info = {
            'model_name': model_name,
            'format': format,
            'export_time': datetime.now().isoformat(),
            'export_path': str(export_path),
            'model_architecture': str(model)
        }
        
        info_path = export_dir / f"{model_name}_export_info.json"
        with open(info_path, 'w', encoding='utf-8') as f:
            json.dump(export_info, f, indent=2)
        
        logger.info(f"✅ 导出模型: {export_path} (格式: {format})")
        return export_path

def save_training_history(history: Dict[str, Any], save_path: Path):
    """保存训练历史"""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    history_data = {
        'saved_time': datetime.now().isoformat(),
        'history': history
    }
    
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(history_data, f, indent=2)
    
    logger.info(f"✅ 保存训练历史: {save_path}")

def load_training_history(load_path: Path) -> Dict[str, Any]:
    """加载训练历史"""
    if not load_path.exists():
        logger.warning(f"训练历史文件不存在: {load_path}")
        return {}
    
    with open(load_path, 'r', encoding='utf-8') as f:
        history_data = json.load(f)
    
    logger.info(f"✅ 加载训练历史: {load_path}")
    return history_data['history']