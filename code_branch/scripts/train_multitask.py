import os, yaml, torch
from torch.utils.data import DataLoader
from data.datasets.multitask_dataset import MultiTaskDataset
from data.collate import multitask_collate_fn
from models.multitask_model import MultiTaskModel
from losses.aggregator import MultiTaskLossAggregator
from engines.trainer import Trainer
from utils.seed import set_seed
from utils.logger import get_logger

def load_yaml(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def main():
    cfg_data = load_yaml('configs/data.yaml')
    cfg_model = load_yaml('configs/model.yaml')
    cfg_train = load_yaml('configs/train.yaml')

    set_seed(cfg_train.get('seed', 42))
    logger = get_logger()

    train_ds = MultiTaskDataset(cfg_data['datasets']['train'], classes=cfg_data['classes'], img_size=cfg_data['img_size'], split='train')
    val_ds   = MultiTaskDataset(cfg_data['datasets']['val'], classes=cfg_data['classes'], img_size=cfg_data['img_size'], split='val')

    train_loader = DataLoader(train_ds, batch_size=cfg_train['train']['batch_size'], shuffle=True,
                              num_workers=cfg_train['train']['workers'], collate_fn=multitask_collate_fn, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=cfg_train['train']['batch_size'], shuffle=False,
                              num_workers=cfg_train['train']['workers'], collate_fn=multitask_collate_fn, pin_memory=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MultiTaskModel(cfg_model).to(device)

    loss_agg = MultiTaskLossAggregator(cfg_train['loss'], num_tasks=2).to(device)

    trainer = Trainer(model=model, loss_agg=loss_agg, device=device, cfg_train=cfg_train, logger=logger)
    trainer.fit(train_loader, val_loader)

if __name__ == '__main__':
    main()