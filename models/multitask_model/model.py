import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.provider.y7_provider import Y7FeatureProvider
from models.detector.neck_head import YoloV7Head
from models.enhancer.enhancer import ImprovedEnhancer

class CollaborativeMultiTaskModel(nn.Module):
    
    def __init__(self, cfg, pretrained_path, training_mode="simulate_pretrain", **kwargs):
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

        # backbone/provider 相关配置
        y7_ckpt = pretrained_path or backbone_cfg.get('ckpt', 'weights/yolov7.pt')
        freeze_fp = backbone_cfg.get('freeze', True)
        device_fp = backbone_cfg.get('device', 'cpu')
        device = torch.device(device_fp)

        # 先创建 feature provider（不传 det_head），以便让它通过 probe 返回真实特征通道
        self.feature_provider = Y7FeatureProvider(
            ckpt_path=y7_ckpt,
            device=device_fp,
            freeze=freeze_fp
        )

        # 使用一个 dummy 输入来触发 provider 的 probe（provider 会 print 探测信息）
        # 从 cfg 或 detector_cfg 获取期望的输入尺寸，没提供时用 640
        input_size = model_cfg.get('input_size',
                      backbone_cfg.get('input_size',
                      detector_cfg.get('input_size', 640)))
        # 保证为整数
        if isinstance(input_size, (list, tuple)):
            h, w = input_size[0], input_size[1]
        else:
            h = w = int(input_size)

        # 构造 dummy（batch=1）
        dummy = torch.zeros(1, 3, h, w, device=device)
        # provider.forward 会执行 probe 并返回 {"p3","p4","p5"}
        with torch.no_grad():
            feats_sample = self.feature_provider(dummy)

        # 读取真实通道数
        p3_ch = int(feats_sample['p3'].shape[1])
        p4_ch = int(feats_sample['p4'].shape[1])
        p5_ch = int(feats_sample['p5'].shape[1])
        real_in_channels = (p3_ch, p4_ch, p5_ch)
        print(f"[CollaborativeMultiTaskModel] Detected feature channels from provider: p3={p3_ch}, p4={p4_ch}, p5={p5_ch}")

        # 根据 provider 返回的真实通道数构造 det_head（确保通道对齐）
        self.det_head = YoloV7Head(
            num_classes=self.num_classes,
            num_anchors=detector_cfg.get('num_anchors', 3),
            in_channels=real_in_channels
        )
        # 将新 head 指回 provider（若 provider 期望持有 det_head）
        try:
            self.feature_provider.det_head = self.det_head
        except Exception:
            pass

        # 将 det_head 移到 provider 相同 device（若需要）
        try:
            self.det_head.to(device)
        except Exception:
            pass

        # 3) Enhancer 配置（保持不变）
        # 输入源：优先 p3；如果你配置了用 c2 而特征中没有 c2，则回退到 p3
        self.enh_in_key = enhancer_cfg.get('input_key', 'p3')
        self.enh_skip_key = enhancer_cfg.get('skip_key', 'c1')   # 目前支持 c1（provider不返回c1时为None）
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

        # 输入通道自适配（当 enhancer 的 in_channels 与选定输入特征通道不一致时）
        # p3 默认 256；c2（若可用）为 512
        self.enh_adapter = nn.Identity()
        if self.enh_in_key == 'p3' and enh_in_ch != 256:
            self.enh_adapter = nn.Conv2d(256, enh_in_ch, kernel_size=1, stride=1, padding=0, bias=False)
        elif self.enh_in_key == 'c2' and enh_in_ch != 512:
            self.enh_adapter = nn.Conv2d(512, enh_in_ch, kernel_size=1, stride=1, padding=0, bias=False)

        # 4) 可选：加载增强器预训练
        if training_mode == "load_pretrained" and pretrained_path:
            self._load_pretrained_enhancer(pretrained_path)

        # 训练参数控制：特征提供器通常冻结；训练检测头与增强器
        for p in self.det_head.parameters():
            p.requires_grad = True
        for p in self.enhancer.parameters():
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
        
        # 提取 P3/P4/P5 三尺度特征（来自官方 YOLOv7）
        feats = self.feature_provider(x)  # {'p3','p4','p5'}
        # print("DEBUG model.forward feats keys:", list(feats.keys()))
        # for k,v in feats.items():
        #     print(f"DEBUG model.forward feats['{k}'] shape:", getattr(v,'shape', None))
        # 检测头
        preds = self.det_head(feats)  # list: [p3_out, p4_out, p5_out]

        # Enhancer 输入：优先用 p3；若配置了 c2 且不可用则回退到 p3
        if self.enh_in_key == 'p3':
            enh_in = feats['p3']
        elif self.enh_in_key == 'c2' and ('c2' in feats):
            enh_in = feats['c2']
        else:
            enh_in = feats['p3']
        enh_in = self.enh_adapter(enh_in)

        # skip 特征（provider不提供 c1，传 None 即可）
        skip = {'c1': feats.get('c1', None)}
        enhanced_img = self.enhancer(enh_in, original_img=x, skip_features=skip)

        if not return_aux:
            return {
                'preds': preds,
                'enhanced_img': enhanced_img,
                'num_classes': self.num_classes
            }

        # 辅助输出：对增强后的图再提一次特征
        with torch.no_grad():
            enhanced_feats = self.feature_provider(enhanced_img.detach())

        original_feats_list = [feats['p3'], feats['p4'], feats['p5']]
        enhanced_feats_list = [enhanced_feats['p3'], enhanced_feats['p4'], enhanced_feats['p5']]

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

__all__ = ["MultiTaskModel", "create_multitask_model"]