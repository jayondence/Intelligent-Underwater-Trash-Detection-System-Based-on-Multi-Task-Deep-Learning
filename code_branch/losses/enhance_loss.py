import torch
import torch.nn.functional as F

def l1_loss(pred, target):
    return F.l1_loss(pred, target)

def ssim_loss(pred, target, C1=0.01**2, C2=0.03**2):
    # 简化版SSIM（窗口/通道处理省略），建议替换为更可靠实现
    mu_x = pred.mean([2,3], keepdim=True)
    mu_y = target.mean([2,3], keepdim=True)
    sigma_x = ((pred - mu_x) ** 2).mean([2,3], keepdim=True)
    sigma_y = ((target - mu_y) ** 2).mean([2,3], keepdim=True)
    sigma_xy = ((pred - mu_x)*(target - mu_y)).mean([2,3], keepdim=True)
    ssim = ((2*mu_x*mu_y + C1)*(2*sigma_xy + C2)) / ((mu_x**2 + mu_y**2 + C1)*(sigma_x + sigma_y + C2))
    return (1 - ssim).mean()

def enhance_loss(pred, target, weights):
    loss = 0.0
    logs = {}
    if target is None:
        return torch.tensor(0.0, device=pred.device), {'enh_total': 0.0}
    if weights.get('l1', 0)>0:
        l1 = l1_loss(pred, target) * weights['l1']; loss += l1; logs['l1'] = l1.item()
    if weights.get('ssim', 0)>0:
        ssim = ssim_loss(pred, target) * weights['ssim']; loss += ssim; logs['ssim'] = ssim.item()
    # 可选LPIPS等
    logs['enh_total'] = float(loss.item())
    return loss, logs