def multitask_collate_fn(batch):
    import torch
    images = torch.stack([b['image'] for b in batch], dim=0)
    det_targets = []
    for b in batch:
        det_targets.append(b['det_targets'])  # 变长列表保持list
    has_det = torch.stack([b['has_det'] for b in batch], dim=0)
    has_enh = torch.stack([b['has_enh'] for b in batch], dim=0)
    enh_targets = [b['enh_targets'] for b in batch]  # 可能为None
    meta = [b['meta'] for b in batch]
    return {'images': images, 'det_targets': det_targets, 'has_det': has_det,
            'enh_targets': enh_targets, 'has_enh': has_enh, 'meta': meta}