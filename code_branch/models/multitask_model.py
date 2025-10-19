import torch
import torch.nn as nn
from models.backbones.yolov7_backbone import TinyBackbone
from models.necks.fpn_panet import SimpleFPN
from models.heads.yolo_head import DummyYOLOHead
from models.decoders.enhance_unet import SimpleUNet

class MultiTaskModel(nn.Module):
    def __init__(self, cfg_model):
        super().__init__()
        # 占位实现：可替换为真实YOLOv7 backbone/neck/head
        self.backbone = TinyBackbone()
        self.neck = SimpleFPN(in_channels=[64,128,256], out_channels=[128,256,512])
        self.det_head = DummyYOLOHead(num_classes=cfg_model['heads']['detection']['num_classes'])
        self.enh_decoder = SimpleUNet(in_ch=3, base_ch=cfg_model['heads']['enhancement']['base_channels'])

    def forward(self, x, mode='train'):
        feats = self.backbone(x)          # list of feature maps
        fpn_feats = self.neck(feats)      # list for detection head
        det_outputs = self.det_head(fpn_feats)
        # 增强分支直接以输入为编码器输入，或使用浅层特征拼接（此处简化直连输入）
        enh_out = self.enh_decoder(x)
        return {'det_outputs': det_outputs, 'enhanced': enh_out}