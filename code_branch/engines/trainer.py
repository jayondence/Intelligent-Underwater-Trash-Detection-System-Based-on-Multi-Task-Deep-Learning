import torch, os, time
from torch.cuda.amp import GradScaler, autocast
from utils.checkpoint import save_checkpoint

class Trainer:
    def __init__(self, model, loss_agg, device, cfg_train, logger):
        self.model = model
        self.loss_agg = loss_agg
        self.device = device
        self.cfg = cfg_train
        self.logger = logger
        self.scaler = GradScaler(enabled=cfg_train['train']['amp'])
        self.optimizer = self._build_optimizer()
        self.scheduler = None  # TODO: build from cfg
        self.start_epoch = 0
        os.makedirs(self.cfg['save']['out_dir'], exist_ok=True)

    def _build_optimizer(self):
        name = self.cfg['optimizer']['name'].lower()
        if name=='adamw':
            return torch.optim.AdamW(self.model.parameters(),
                                     lr=self.cfg['optimizer']['lr'],
                                     weight_decay=self.cfg['optimizer']['weight_decay'])
        elif name=='sgd':
            return torch.optim.SGD(self.model.parameters(),
                                   lr=self.cfg['optimizer']['lr'],
                                   momentum=0.9, weight_decay=self.cfg['optimizer']['weight_decay'])
        else:
            raise ValueError(f"Unknown optimizer {name}")

    def fit(self, train_loader, val_loader=None):
        epochs = self.cfg['train']['epochs']
        for epoch in range(self.start_epoch, epochs):
            self.model.train()
            t0 = time.time(); running = 0.0
            for it, batch in enumerate(train_loader):
                images = batch['images'].to(self.device, non_blocking=True)
                with autocast(enabled=self.cfg['train']['amp']):
                    outputs = self.model(images, mode='train')
                    loss, logs = self.loss_agg(outputs, batch)
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer); self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)

                running += loss.item()
                if (it+1) % 10 == 0:
                    self.logger.info(f"Epoch {epoch} Iter {it+1}/{len(train_loader)} loss {running/(it+1):.4f}")

            self.logger.info(f"Epoch {epoch} train_loss {running/len(train_loader):.4f} time {time.time()-t0:.1f}s")
            if val_loader and (epoch % self.cfg['eval']['interval'] == 0):
                self.validate(val_loader, epoch)

            save_path = os.path.join(self.cfg['save']['out_dir'], f"epoch_{epoch}.pt")
            save_checkpoint(self.model, self.optimizer, epoch, save_path)

    @torch.no_grad()
    def validate(self, val_loader, epoch):
        self.model.eval()
        total = 0.0
        for batch in val_loader:
            images = batch['images'].to(self.device, non_blocking=True)
            outputs = self.model(images, mode='eval')
            loss, _ = self.loss_agg(outputs, batch)
            total += loss.item()
        avg = total/len(val_loader)
        self.logger.info(f"[VAL] Epoch {epoch} loss {avg:.4f}")