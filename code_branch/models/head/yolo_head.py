import torch.nn as nn

class DummyYOLOHead(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        # 占位：每个尺度一个小卷积预测层
        self.pred_layers = nn.ModuleList([nn.Conv2d(ch, (num_classes+5), 1) for ch in [128,256,512]])

    def forward(self, feats):
        # 返回原始预测张量列表（每尺度 B,C,H,W），供损失解析
        outs = []
        for f, pred in zip(feats, self.pred_layers):
            outs.append(pred(f))
        return outs