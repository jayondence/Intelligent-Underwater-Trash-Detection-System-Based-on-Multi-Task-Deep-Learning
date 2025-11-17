# utils/checkpoint.py
"""模型检查点和导出工具 - 支持间隔保存"""
import torch
import json
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime
from .logging import get_logger

logger = get_logger(__name__)

class CheckpointManager:
    """检查点管理器 - 支持间隔保存"""
    
    def __init__(self, checkpoint_dir: Path, checkpoint_interval: int = 5):
        """
        初始化检查点管理器
        
        Args:
            checkpoint_dir: 检查点保存目录
            checkpoint_interval: 检查点保存间隔（每隔多少epoch保存一次）
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_interval = checkpoint_interval  # 🎯 新增：保存间隔
        
        logger.info(f"初始化检查点管理器 - 目录: {checkpoint_dir}, 保存间隔: {checkpoint_interval} epoch")
    
    def save_checkpoint(self, model, optimizer, epoch: int, 
                       train_stats: Dict[str, Any] = None,
                       val_stats: Dict[str, Any] = None,
                       is_best: bool = False,
                       scheduler = None,  # 🎯 新增：调度器参数
                       additional_info: Dict[str, Any] = None) -> Path:
        """保存模型检查点 - 支持间隔保存和调度器状态"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'timestamp': datetime.now().isoformat(),
            'is_best': is_best,
            'checkpoint_interval': self.checkpoint_interval  # 🎯 保存配置信息
        }
        
        # 🎯 新增：保存调度器状态
        if scheduler is not None:
            checkpoint['scheduler_state_dict'] = scheduler.state_dict()
            checkpoint['scheduler_type'] = type(scheduler).__name__
        
        if train_stats:
            checkpoint['train_stats'] = train_stats
        if val_stats:
            checkpoint['val_stats'] = val_stats
        if additional_info:
            checkpoint['additional_info'] = additional_info
        
        saved_paths = []
        
        # 🎯 策略1: 总是保存最佳模型
        if is_best:
            best_path = self.checkpoint_dir / "best_model.pth"
            torch.save(checkpoint, best_path)
            saved_paths.append(best_path)
            logger.info(f"✅ 保存最佳模型: {best_path} (epoch {epoch}, 损失: {val_stats.get('val_total_loss', 'N/A')})")
        
        # 🎯 策略2: 按间隔保存检查点
        if epoch % self.checkpoint_interval == 0:
            checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch:03d}.pth"
            torch.save(checkpoint, checkpoint_path)
            saved_paths.append(checkpoint_path)
            logger.info(f"💾 保存间隔检查点: {checkpoint_path}")
        
        # 🎯 策略3: 总是保存最新模型（覆盖）
        latest_path = self.checkpoint_dir / "latest_model.pth"
        torch.save(checkpoint, latest_path)
        saved_paths.append(latest_path)
        
        # 🎯 策略4: 每10个epoch保存一次永久检查点（不覆盖）
        if epoch % 10 == 0:
            permanent_path = self.checkpoint_dir / f"permanent_epoch_{epoch:03d}.pth"
            torch.save(checkpoint, permanent_path)
            saved_paths.append(permanent_path)
            logger.info(f"🔒 保存永久检查点: {permanent_path}")
        
        # 记录保存信息
        if len(saved_paths) > 1:
            logger.info(f"📁 本epoch共保存 {len(saved_paths)} 个检查点文件")
        
        return saved_paths[0] if saved_paths else latest_path
    
    def load_checkpoint(self, checkpoint_path: Path, model, optimizer=None, 
                       scheduler=None,  # 🎯 新增：调度器参数
                       device: torch.device = None) -> Dict[str, Any]:
        """加载模型检查点 - 支持调度器状态恢复"""
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        # 加载模型状态
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # 加载优化器状态
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # 🎯 新增：加载调度器状态
        if scheduler is not None and 'scheduler_state_dict' in checkpoint:
            try:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                logger.info(f"✅ 恢复调度器状态: {checkpoint.get('scheduler_type', 'Unknown')}")
            except Exception as e:
                logger.warning(f"⚠️ 调度器状态恢复失败: {e}")
        
        # 恢复检查点间隔配置
        if 'checkpoint_interval' in checkpoint:
            self.checkpoint_interval = checkpoint['checkpoint_interval']
        
        logger.info(f"✅ 加载检查点: {checkpoint_path}")
        logger.info(f"   epoch: {checkpoint['epoch']}, best: {checkpoint.get('is_best', False)}")
        
        return checkpoint
    
    def get_latest_checkpoint(self) -> Optional[Path]:
        """获取最新的检查点"""
        latest_path = self.checkpoint_dir / "latest_model.pth"
        return latest_path if latest_path.exists() else None
    
    def get_best_checkpoint(self) -> Optional[Path]:
        """获取最佳检查点"""
        best_path = self.checkpoint_dir / "best_model.pth"
        return best_path if best_path.exists() else None
    
    def get_checkpoint_by_epoch(self, epoch: int) -> Optional[Path]:
        """根据epoch获取检查点"""
        checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch:03d}.pth"
        return checkpoint_path if checkpoint_path.exists() else None
    
    def get_permanent_checkpoints(self) -> list[Path]:
        """获取所有永久检查点"""
        permanent_files = list(self.checkpoint_dir.glob("permanent_epoch_*.pth"))
        permanent_files.sort(key=lambda x: int(x.stem.split('_')[-1]))
        return permanent_files
    
    def cleanup_old_checkpoints(self, keep_last_n: int = 5):
        """清理旧的间隔检查点，保留最新的几个"""
        checkpoint_files = list(self.checkpoint_dir.glob("checkpoint_epoch_*.pth"))
        if len(checkpoint_files) <= keep_last_n:
            return
        
        # 按epoch编号排序
        checkpoint_files.sort(key=lambda x: int(x.stem.split('_')[-1]))
        
        # 删除旧的检查点（保留最新的keep_last_n个）
        files_to_delete = checkpoint_files[:-keep_last_n]
        for file_path in files_to_delete:
            try:
                file_path.unlink()
                logger.info(f"🗑️ 清理旧检查点: {file_path}")
            except Exception as e:
                logger.warning(f"⚠️ 清理检查点失败 {file_path}: {e}")
    
    def export_model(self, model, export_dir: Path, format: str = "pytorch",
                    model_name: str = "multitask_model", 
                    input_size: tuple = (1, 3, 640, 640)) -> Path:
        """导出模型为不同格式 - 改进版本"""
        export_dir.mkdir(parents=True, exist_ok=True)
        
        if format == "pytorch":
            # 导出为PyTorch格式
            export_path = export_dir / f"{model_name}.pth"
            torch.save({
                'model_state_dict': model.state_dict(),
                'model_architecture': str(model),
                'export_time': datetime.now().isoformat(),
                'format': 'pytorch'
            }, export_path)
        
        elif format == "torchscript":
            # 导出为TorchScript
            try:
                # 🎯 使用配置的输入尺寸
                example_input = torch.randn(*input_size)
                
                # 设置为评估模式
                model.eval()
                
                # 跟踪模型
                traced_script = torch.jit.trace(model, example_input)
                export_path = export_dir / f"{model_name}.pt"
                traced_script.save(export_path)
                
                logger.info(f"✅ TorchScript导出成功 - 输入尺寸: {input_size}")
                
            except Exception as e:
                logger.error(f"❌ TorchScript导出失败: {e}")
                return None
        
        elif format == "onnx":
            # 导出为ONNX格式
            try:
                example_input = torch.randn(*input_size)
                export_path = export_dir / f"{model_name}.onnx"
                
                torch.onnx.export(
                    model,
                    example_input,
                    export_path,
                    export_params=True,
                    opset_version=11,
                    input_names=['input'],
                    output_names=['output'],
                    dynamic_axes={
                        'input': {0: 'batch_size'},
                        'output': {0: 'batch_size'}
                    }
                )
                logger.info(f"✅ ONNX导出成功: {export_path}")
                
            except ImportError:
                logger.error("❌ ONNX导出失败: 未安装onnx包")
                return None
            except Exception as e:
                logger.error(f"❌ ONNX导出失败: {e}")
                return None
        
        else:
            logger.error(f"❌ 不支持的导出格式: {format}")
            return None
        
        # 保存导出信息
        export_info = {
            'model_name': model_name,
            'format': format,
            'export_time': datetime.now().isoformat(),
            'export_path': str(export_path),
            'input_size': input_size,
            'model_architecture': str(model)[:500]  # 限制长度
        }
        
        info_path = export_dir / f"{model_name}_export_info.json"
        with open(info_path, 'w', encoding='utf-8') as f:
            json.dump(export_info, f, indent=2, ensure_ascii=False)
        
        logger.info(f"✅ 导出模型: {export_path} (格式: {format})")
        return export_path

    def get_checkpoint_info(self, checkpoint_path: Path) -> Dict[str, Any]:
        """获取检查点信息"""
        try:
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            info = {
                'path': str(checkpoint_path),
                'epoch': checkpoint.get('epoch', 'Unknown'),
                'is_best': checkpoint.get('is_best', False),
                'timestamp': checkpoint.get('timestamp', 'Unknown'),
                'train_stats': checkpoint.get('train_stats', {}),
                'val_stats': checkpoint.get('val_stats', {}),
                'file_size_mb': checkpoint_path.stat().st_size / (1024 * 1024)
            }
            return info
        except Exception as e:
            logger.error(f"获取检查点信息失败: {e}")
            return {}

def save_training_history(history: Dict[str, Any], save_path: Path):
    """保存训练历史"""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    history_data = {
        'saved_time': datetime.now().isoformat(),
        'history': history,
        'total_epochs': len(history.get('train_total_loss', [])),
        'best_val_loss': min(history.get('val_total_loss', [float('inf')]))
    }
    
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(history_data, f, indent=2, ensure_ascii=False)
    
    logger.info(f"✅ 保存训练历史: {save_path}")

def load_training_history(load_path: Path) -> Dict[str, Any]:
    """加载训练历史"""
    if not load_path.exists():
        logger.warning(f"训练历史文件不存在: {load_path}")
        return {}
    
    try:
        with open(load_path, 'r', encoding='utf-8') as f:
            history_data = json.load(f)
        
        logger.info(f"✅ 加载训练历史: {load_path}")
        return history_data['history']
    except Exception as e:
        logger.error(f"加载训练历史失败: {e}")
        return {}