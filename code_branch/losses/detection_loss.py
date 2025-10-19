import torch

class DummyDetectionLoss:
    # 占位：请替换为真实YOLO损失（分类/置信/回归）
    def __init__(self, num_classes):
        self.num_classes = num_classes
    def __call__(self, det_outputs, det_targets):
        # det_outputs: list of tensors per scale, det_targets: list of dict per image
        loss = torch.tensor(0.0, device=det_outputs[0].device)
        # TODO: 解析输出到锚框、分配正负样本、计算IoU与分类损失
        logs = {'det_box': 0.0, 'det_obj': 0.0, 'det_cls': 0.0}
        return loss, logs