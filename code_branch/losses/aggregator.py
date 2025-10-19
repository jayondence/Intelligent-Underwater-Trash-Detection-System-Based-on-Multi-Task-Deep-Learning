import torch
from losses.enhance_loss import enhance_loss
from losses.detection_loss import DummyDetectionLoss
from losses.loss_weights import UncertaintyWeighting

class MultiTaskLossAggregator(torch.nn.Module):
    def __init__(self, cfg_loss, num_tasks=2, num_classes=5):
        super().__init__()
        self.cfg = cfg_loss
        self.det_loss_fn = DummyDetectionLoss(num_classes=num_classes)
        self.weighter = UncertaintyWeighting(('det','enh')) if cfg_loss['weighting']=='uncertainty' else None
        self.enh_weights = cfg_loss.get('enh_losses', {'l1':1.0,'ssim':1.0})

    def forward(self, outputs, batch):
        det_outs = outputs['det_outputs']  # list of scales
        enh_out = outputs['enhanced']      # Bx3xHxW
        # 检测损失
        det_loss, det_logs = self.det_loss_fn(det_outs, batch['det_targets'])
        # 增强损失（仅对有参考的样本计算）
        enh_loss = None
        if any([t is not None for t in batch['enh_targets']]):
            # 对齐有参考的索引
            import torch
            masks = [i for i,t in enumerate(batch['enh_targets']) if t is not None]
            if masks:
                pred = enh_out[masks]
                targ = torch.stack([batch['enh_targets'][i].to(pred.device) for i in masks], dim=0)
                enh_loss, enh_logs = enhance_loss(pred, targ, self.enh_weights)
            else:
                enh_loss, enh_logs = torch.tensor(0.0, device=enh_out.device), {'enh_total':0.0}
        else:
            enh_loss, enh_logs = torch.tensor(0.0, device=enh_out.device), {'enh_total':0.0}

        # 加权
        if self.weighter:
            total, weight_logs = self.weighter({'det': det_loss, 'enh': enh_loss})
        else:
            total = self.cfg['lambda_det']*det_loss + self.cfg['lambda_enh']*enh_loss
            weight_logs = {'task_weights': {'det': self.cfg['lambda_det'], 'enh': self.cfg['lambda_enh']}}

        logs = {}
        logs.update(det_logs); logs.update(enh_logs); logs.update(weight_logs)
        return total, logs