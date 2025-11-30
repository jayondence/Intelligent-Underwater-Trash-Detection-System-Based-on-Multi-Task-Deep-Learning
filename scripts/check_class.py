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
from models.multitask_model.model import CollaborativeMultiTaskModel
import inspect, torch.nn as nn

configs = get_config(use_experiment_config=True, create_exp_dir=True)
full_config = configs.get('experiment', configs)
training_config = full_config.get('training', {})
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
training_mode = training_config.get('training_mode', 'simulate_pretrain')
pretrained_path = training_config.get('enhancer_pretrained_path', None)
from models.multitask_model.model import create_multitask_model
model = create_multitask_model(
            cfg=full_config,
            training_mode=training_mode,
            pretrained_path=pretrained_path
        ).to(device)
print(full_config,1)
print(training_mode,2)
print(pretrained_path,3)
print(type(model),4)
print("[DEBUG] is class:", inspect.isclass(CollaborativeMultiTaskModel))
print("[DEBUG] init signature:", inspect.signature(CollaborativeMultiTaskModel.__init__))
try:
    m = CollaborativeMultiTaskModel(cfg=full_config, training_mode=training_mode, pretrained_path=pretrained_path)
    print("[DEBUG] constructed OK, isinstance nn.Module:", isinstance(m, nn.Module))
except TypeError as e:
    print("[DEBUG] TypeError when constructing:", e)

import inspect


sig = inspect.signature(CollaborativeMultiTaskModel.__init__)
for name, p in sig.parameters.items():
    print(name, p.kind)

# import inspect
# from models.multitask_model.model import CollaborativeMultiTaskModel
# sig = inspect.signature(CollaborativeMultiTaskModel.init)
# print("[sig]", sig)

# for name, p in sig.parameters.items():
#     print(name, p.kind) # 观察是不是 POSITIONAL_ONLY


# try:
#     co = CollaborativeMultiTaskModel.init.code
#     print("posonly:", co.co_posonlyargcount)
# except Exception as e:
#     print("cannot read code object:", e)

# print("class file:", inspect.getsourcefile(CollaborativeMultiTaskModel))
# print("init file:", inspect.getsourcefile(CollaborativeMultiTaskModel.init))