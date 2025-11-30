import torch
from collections import Counter
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import logging

from configs import get_config
from utils1.logging import setup_logging, get_logger
from data.multitask_dataset import MultiTaskDataset, multitask_collate
from engines.trainer import Trainer
from losses.multitask_loss import MultiTaskLoss
from utils1.training import create_optimizer_improved, create_scheduler_improved
from utils1.load_dataset import load_existing_data_config

def preview_src_keys(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location='cpu')
# 提取并标准化
    if isinstance(ckpt, dict):
        if 'model' in ckpt and hasattr(ckpt['model'], 'state_dict'):
            sd = dict(ckpt['model'].state_dict())
        elif 'state_dict' in ckpt and isinstance(ckpt['state_dict'], dict):
            sd = dict(ckpt['state_dict'])
        else:
            # 有些 ckpt 直接就是 state_dict（字典里存 tensor）
            sd = {k: v for k, v in ckpt.items() if isinstance(v, torch.Tensor)}
    else:
        # 不是 dict，通常不符合 YOLOv7 的保存格式
        raise TypeError(f"未知的 ckpt 类型: {type(ckpt)}")

    def norm(k):
        for p in ('module.', 'model.', 'ema.'):
            if k.startswith(p):
                k = k[len(p):]
        return k

    sd_norm = {norm(k): v for k, v in sd.items()}
    keys = list(sd_norm.keys())
    print("[SRC] sample keys:", keys[:20])
    return sd_norm

def preview_tgt_prefixes(model):
    keys = list(model.state_dict().keys())
    top = [k.split('.')[0] for k in keys]
    cnt = Counter(top)
    print("[TGT] top-level prefixes:", cnt.most_common(10))
    print("[TGT] sample keys:", keys[:20])


configs = get_config(use_experiment_config=True, create_exp_dir=True)
    # 兼容两种返回格式：优先取 'experiment'，否则直接用根
full_config = configs.get('experiment', configs)
dataset_config = full_config.get('dataset', {})
model_config = full_config.get('model', {})
training_config = full_config.get('training', {})
logging_config = full_config.get('logging', {})
exp_meta = full_config.get('experiment', {})
sd_src_norm = preview_src_keys('weights/yolov7.pt')
from models.multitask_model.model import create_multitask_model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
training_mode = training_config.get('training_mode', 'simulate_pretrain')
pretrained_path = training_config.get('pretrained_enhancer_path', None)
model = create_multitask_model(
            cfg=full_config,
            training_mode=training_mode,
            pretrained_path=pretrained_path
        ).to(device)
preview_tgt_prefixes(model)