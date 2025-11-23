import os
import torch
import torch.nn as nn
import torch.nn.functional as F


from models.backbone.shared_encoder import SharedEncoder
from models.detector.neck_head import YoloV7Neck, YoloV7Head
from models.enhancer.enhancer import ImprovedEnhancer

class CollaborativeMultiTaskModel(nn.Module):

    def __init__(self, cfg, pretrained_path,training_mode="simulate_pretrain",**kwargs):
        super().__init__()
        if cfg is None:
            cfg = kwargs.get('cfg') or kwargs.get('config') or kwargs.get('config_dict') or {}
            self.cfg = cfg
            self.training_mode_tag = training_mode or kwargs.get('training_mode', 'simulate_pretrain')
            pretrained_path = pretrained_path or kwargs.get('pretrained_path', None)
        cfg = cfg or {}
        self.cfg = cfg
        self.training_mode_tag = training_mode


        model_cfg = cfg.get('model', {})
        backbone_cfg = model_cfg.get('backbone', {})
        detector_cfg = model_cfg.get('detector', {})
        enhancer_cfg = model_cfg.get('enhancer', {})

        self.num_classes = model_cfg.get('num_classes', 22)

        # 1) Backbone
        self.backbone = SharedEncoder(
            pretrained=backbone_cfg.get('pretrained', True),
            freeze_stages=backbone_cfg.get('freeze_stages', None)
        )

        # 2) Neck + Head
        self.neck = YoloV7Neck()
        self.det_head = YoloV7Head(
            num_classes=self.num_classes,
            num_anchors=detector_cfg.get('num_anchors', 3)
        )

        # 3) Enhancer 配置读取（与当前配置文件键一致）
        # 输入源：'p3'(256通道) 或 'c2'(512通道)
        self.enh_in_key = enhancer_cfg.get('input_key', 'p3')
        self.enh_skip_key = enhancer_cfg.get('skip_key', 'c1')   # 目前支持 c1
        enh_in_ch = enhancer_cfg.get('in_channels', 256)
        base_ch = enhancer_cfg.get('base_channels', 32)
        num_ups = enhancer_cfg.get('num_upsamples', 3)
        skip_c1_ch = enhancer_cfg.get('skip_c1_channels', 256)
        use_residual = enhancer_cfg.get('use_residual', True)

        self.enhancer = ImprovedEnhancer(
            in_channels=enh_in_ch,
            base_channels=base_ch,
            num_upsamples=num_ups,
            skip_c1_channels=skip_c1_ch,
            use_residual=use_residual
        )
        # 残差初值
        if 'residual_scale_init' in enhancer_cfg:
            with torch.no_grad():
                self.enhancer.residual_scale.fill_(float(enhancer_cfg['residual_scale_init']))

        # 输入通道自适配（当 in_channels 与选定输入特征通道不一致时）
        if self.enh_in_key == 'p3' and enh_in_ch != 256:
            self.enh_adapter = nn.Conv2d(256, enh_in_ch, kernel_size=1, stride=1, padding=0, bias=False)
        elif self.enh_in_key == 'c2' and enh_in_ch != 512:
            self.enh_adapter = nn.Conv2d(512, enh_in_ch, kernel_size=1, stride=1, padding=0, bias=False)
        else:
            self.enh_adapter = nn.Identity()

        # 4) 可选：加载增强器预训练
        if training_mode == "load_pretrained" and pretrained_path:
            self._load_pretrained_enhancer(pretrained_path)

        for m in [self.neck, self.det_head, self.enhancer]:
            for p in m.parameters():
                p.requires_grad = True

    def _load_pretrained_enhancer(self, pretrained_path):
        if os.path.exists(pretrained_path):
            try:
                state = torch.load(pretrained_path, map_location='cpu')
                cur = self.enhancer.state_dict()
                matched = {k: v for k, v in state.items() if k in cur and cur[k].shape == v.shape}
                if matched:
                    cur.update(matched)
                    self.enhancer.load_state_dict(cur)
                    print(f"Loaded enhancer pretrained: {len(matched)}/{len(cur)} params matched.")
                else:
                    print("No matching weights for enhancer.")
            except Exception as e:
                print(f"Load enhancer pretrained failed: {e}")
        else:
            print(f"Enhancer pretrained not found: {pretrained_path}")

    def forward(self, x: torch.Tensor, return_aux: bool = False, training_mode: bool = None):
# 向后兼容：如果传了 training_mode，就用它来控制 return_aux
        if training_mode is not None:
            return_aux = bool(training_mode)

        
        # Backbone
        feats = self.backbone(x)  # {'c1','c2','c3','c4'}

        # Neck
        neck_out = self.neck(feats)  # {'p3','p4','p5'}

        # Detect Head
        preds = self.det_head(neck_out)  # list: [p3_out, p4_out, p5_out]

        # Enhancer 输入与 skip 同之前...
        if self.enh_in_key == 'p3':
            enh_in = neck_out['p3']
        elif self.enh_in_key == 'c2':
            enh_in = feats['c2']
        else:
            enh_in = neck_out['p3']
        enh_in = self.enh_adapter(enh_in)
        skip = {'c1': feats.get('c1', None)}
        enhanced_img = self.enhancer(enh_in, original_img=x, skip_features=skip)

        if not return_aux:
            return {
                'preds': preds,
                'enhanced_img': enhanced_img,
                'num_classes': self.num_classes
            }

        with torch.no_grad():
            enhanced_feats = self.backbone(enhanced_img.detach())

        original_feats_list = [feats['c2'], feats['c3'], feats['c4']]
        enhanced_feats_list = [enhanced_feats['c2'], enhanced_feats['c3'], enhanced_feats['c4']]

        return {
            'preds': preds,
            'enhanced_img': enhanced_img,
            'original_features_dict': feats,
            'enhanced_features_dict': enhanced_feats,
            'original_features': original_feats_list,
            'enhanced_features': enhanced_feats_list,
            'num_classes': self.num_classes
        }

def create_multitask_model(cfg=None, training_mode="simulate_pretrain", pretrained_path=None):
    last_err = None
    # 1) 先用关键字
    try:
        m = CollaborativeMultiTaskModel(cfg=cfg, training_mode=training_mode, pretrained_path=pretrained_path)
        assert isinstance(m, nn.Module)
        return m
    except TypeError as e:
        print(f"[Factory] Keyword init failed: {e}")
        last_err = e
    # 2) 再用位置参数（按你打印的签名顺序）
    try:
        m = CollaborativeMultiTaskModel(cfg, pretrained_path, training_mode)
        assert isinstance(m, nn.Module)
        return m
    except TypeError as e2:
        print(f"[Factory] Positional init failed: {e2}")
        raise RuntimeError(
    "Both keyword and positional init failed for CollaborativeMultiTaskModel. "
    "Please align constructor signature."
    ) from (e2 or last_err)
    

__all__= ["MultiTaskModel", "create_multitask_model"]