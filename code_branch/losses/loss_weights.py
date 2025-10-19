import torch
import torch.nn as nn

class UncertaintyWeighting(nn.Module):
    # Kendall & Gal (2018) 风格；学习每个任务的log_sigma
    def __init__(self, task_names=('det','enh')):
        super().__init__()
        self.task_names = task_names
        self.log_sigma = nn.ParameterDict({t: nn.Parameter(torch.zeros(1)) for t in task_names})
    def forward(self, losses_dict):
        total = 0.0; weights = {}
        for t, l in losses_dict.items():
            if l is None: continue
            w = torch.exp(-self.log_sigma[t])
            total += w * l + 0.5 * self.log_sigma[t]
            weights[t] = w.detach().item()
        return total, {'task_weights': weights}