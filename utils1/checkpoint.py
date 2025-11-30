# utils/checkpoint.py
"""模型检查点和导出工具 - 支持间隔保存"""
import torch
import json
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime
from .logging import get_logger

logger = get_logger(__name__)


from typing import Dict, Tuple, List, Any
import os, json, time

def use_transfer_summary(summary, save_dir='checkpoints', tag='yolov7'):
    matched = summary.get('matched', [])
    skipped = summary.get('skipped_shape', [])
    not_found = summary.get('not_found', [])
    load_res = summary.get('load_result', None)

    
    total_src = len(matched) + len(skipped) + len(not_found)
    coverage = len(matched) / max(total_src, 1)

    print(f"[transfer] coverage={coverage:.3f} matched={len(matched)} skipped_shape={len(skipped)} not_found={len(not_found)}")
    if load_res is not None:
        print(f"[transfer] missing_keys={len(load_res.missing_keys)} unexpected_keys={len(load_res.unexpected_keys)}")

    # 根据覆盖率给出冻结建议：>=0.5 先冻结 backbone，<0.5 不冻结，便于整体自适应
    freeze_backbone = coverage >= 0.5
    print(f"[transfer] freeze_backbone_suggestion={freeze_backbone}")

    # 保存预览到 JSON（完整列表可能很长，这里预览前 100 条）
    ts = time.strftime("%Y%m%d-%H%M%S")
    out = {
        'coverage': coverage,
        'matched_preview': matched[:100],
        'skipped_shape_preview': skipped[:100],
        'not_found_preview': not_found[:100],
        'missing_keys': getattr(load_res, 'missing_keys', []),
        'unexpected_keys': getattr(load_res, 'unexpected_keys', [])
    }
    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(save_dir, f"transfer_summary_{tag}_{ts}.json")
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[transfer] summary saved to {out_path}")

    return freeze_backbone, coverage, out_path


def _extract_state_dict_from_yolov7_ckpt(ckpt: Any) -> Dict[str, torch.Tensor]:
    # 兼容多种 ckpt 格式
    if isinstance(ckpt, dict):
        if 'model' in ckpt and hasattr(ckpt['model'], 'state_dict'):
            sd = ckpt['model'].state_dict()
        elif 'state_dict' in ckpt and isinstance(ckpt['state_dict'], dict):
            sd = ckpt['state_dict']
        else:
        # 可能直接就是 state_dict
            sd = {k: v for k, v in ckpt.items() if isinstance(v, torch.Tensor)}
    else:
        raise TypeError(f"未知的 YOLOv7 ckpt 类型: {type(ckpt)}")
    return dict(sd)

def _normalize_key(k: str) -> str:
# 去掉常见前缀
    for p in ('module.', 'model.', 'ema.'):
        if k.startswith(p):
            k = k[len(p):]
    return k

def load_yolov7_pretrained(
model: torch.nn.Module,
ckpt_path: str,
prefixes_try: Tuple[str, ...] = ('', 'backbone.', 'neck.', 'det_head.'),
exclude_keywords: Tuple[str, ...] = (), # 例如可以加 ('anchor',) 等
device: str = 'cpu',
verbose: bool = True
) -> Dict[str, Any]:

    ckpt = torch.load(ckpt_path, map_location=device)
    sd_src = _extract_state_dict_from_yolov7_ckpt(ckpt)
    sd_src = { _normalize_key(k): v for k, v in sd_src.items() }

    
    sd_tgt = model.state_dict()
    to_load: Dict[str, torch.Tensor] = {}

    matched: List[Tuple[str, str]] = []
    skipped_shape: List[Tuple[str, str, Tuple[int, ...], Tuple[int, ...]]] = []
    not_found: List[str] = []

    # 可选：排除关键词
    if exclude_keywords:
        sd_src = {k: v for k, v in sd_src.items() if not any(ek in k for ek in exclude_keywords)}

    for k_src, v_src in sd_src.items():
        # 先尝试原样匹配
        candidates = [k_src]
        # 再尝试加前缀匹配
        candidates.extend([p + k_src for p in prefixes_try if p])

        chosen = None
        for k_try in candidates:
            if k_try in sd_tgt:
                if sd_tgt[k_try].shape == v_src.shape:
                    chosen = k_try
                    break
                else:
                    skipped_shape.append((k_src, k_try, tuple(v_src.shape), tuple(sd_tgt[k_try].shape)))
                    # 不 break，继续看是否另一个前缀能对上形状
        if chosen is not None:
            to_load[chosen] = v_src
            matched.append((k_src, chosen))
        else:
            not_found.append(k_src)

    missing_before = set(sd_tgt.keys()) - set(to_load.keys())
    res = model.load_state_dict(to_load, strict=False)

    if verbose:
        total_src = len(sd_src)
        print(f"[YOLOv7 transfer] src tensors: {total_src}, matched: {len(matched)}, "
            f"skipped_shape: {len(skipped_shape)}, not_found: {len(not_found)}")
        if res.missing_keys:
            print(f"  -> missing in loaded (ok for新头/增强支路): {len(res.missing_keys)}")
        if res.unexpected_keys:
            print(f"  -> unexpected (通常为不加载的层): {len(res.unexpected_keys)}")
        # 可选打印前若干条用于检查
        preview = 10
        if matched:
            print("  examples of matched:")
            for s, t in matched[:preview]:
                print(f"    {s}  ->  {t}")
        if skipped_shape[:preview]:
            print("  examples of shape-mismatch (跳过):")
            for s, t, a, b in skipped_shape[:preview]:
                print(f"    {s} -> {t} {a} != {b}")

    return {
        'matched': matched,
        'skipped_shape': skipped_shape,
        'not_found': not_found,
        'load_result': res
    }
class CheckpointManager:
    """检查点管理器 - 支持间隔保存"""
    
    def __init__(self, checkpoint_dir: Path, checkpoint_interval: int = 1):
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