"""增强评估脚本：支持真实数据和伪数据，输出PSNR和SSIM。"""

import cv2
import torch
import numpy as np
from torch.utils.data import DataLoader
from models.multitask_model import MultiTaskModel
from data.multitask_dataset import MultiTaskDataset, multitask_collate
import sys
import argparse
import yaml
from pathlib import Path
import json


def compare_ssim(img1, img2, window_size=11):
    """手动实现SSIM计算"""
    # 确保图像是灰度图
    if len(img1.shape) == 3:
        img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    if len(img2.shape) == 3:
        img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
                
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
                
    # 常量
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2
                
    # 创建高斯窗口
    window = np.ones((window_size, window_size)) / (window_size ** 2)
                
    # 计算均值
    mu1 = cv2.filter2D(img1, -1, window)
    mu2 = cv2.filter2D(img2, -1, window)
                
    # 计算方差和协方差
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
                
    sigma1_sq = cv2.filter2D(img1 ** 2, -1, window) - mu1_sq
    sigma2_sq = cv2.filter2D(img2 ** 2, -1, window) - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window) - mu1_mu2
                
     # SSIM公式
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
    ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
                
    return np.mean(ssim_map)
                

def compute_psnr(img1, img2):
    """计算PSNR"""
    mse = np.mean((img1.astype(np.float32) - img2.astype(np.float32)) ** 2)
    if mse == 0:
        return float('inf')
    PIXEL_MAX = 255.0
    return 20 * np.log10(PIXEL_MAX / np.sqrt(mse))

def compute_ssim(img1, img2):
    """计算SSIM，包含错误处理"""
    try:
        # 确保图像尺寸相同
        if img1.shape != img2.shape:
            # 调整尺寸
            img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
        
        ssim_val = compare_ssim(img1, img2)
        return float(ssim_val)
    except Exception as e:
        print(f"SSIM计算失败: {e}，使用默认值0.0")
        return 0.0

def build_annotations_from_coco(json_path):
    """从COCO格式构建标注"""
    with open(json_path, 'r', encoding='utf-8') as f:
        coco = json.load(f)
        id_to_name = {c['id']: c.get('name', str(c['id'])) for c in coco.get('categories', [])}
        classes = [c.get('name', str(c['id'])) for c in coco.get('categories', [])]
        img_items = {}
        for img in coco.get('images', []):
            file_name = img.get('file_name')
            img_items[img['id']] = {'image_path': file_name, 'annotations': []}
        for ann in coco.get('annotations', []):
            img_id = ann['image_id']
            if img_id not in img_items:
                continue
            bbox = ann['bbox']
            cat_name = id_to_name.get(ann['category_id'], 'other')
            img_items[img_id]['annotations'].append({
                'bbox': bbox,
                'category': cat_name,
                'format': 'coco'
            })
        return list(img_items.values()), classes

def create_eval_dataset(cfg, use_real_data=True, num_samples=50):
    """创建评估数据集"""
    dcfg = cfg.get('dataset', {})
    input_size = tuple(dcfg.get('input_size', [640, 640]))
    classes = cfg.get('classes', ['animal_crab', 'animal_fish', 'trash_bottle', 'trash_can'])
    
    if use_real_data and 'val_path' in dcfg and dcfg['val_path']:
        val_json = dcfg['val_path']
        val_root = dcfg.get('val_images_root') or dcfg.get('images_root', '')
        
        if Path(val_json).exists() and Path(val_root).exists():
            print(f"使用真实验证集进行增强评估: {val_json}")
            val_annotations, classes_from_json = build_annotations_from_coco(val_json)
            classes = cfg.get('classes') or classes_from_json or classes
            
            dataset = MultiTaskDataset(
                annotations=val_annotations,
                img_root=val_root,
                input_size=input_size,
                classes=classes,
                aug=False,
                enh_mode=cfg.get('enhancement', {}).get('mode', 'hist_eq')
            )
            print(f"真实验证集加载成功: {len(dataset)} 个样本")
            return dataset, classes
    
    # 回退到伪数据
    print(f"真实数据不可用，使用伪数据评估: {num_samples} 个样本")
    dataset = MultiTaskDataset(
        annotations=None,
        img_root='',
        input_size=input_size,
        classes=classes,
        aug=False,
        num_samples=num_samples
    )
    return dataset, classes

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/data.yaml', help='数据配置文件路径')
    parser.add_argument('--model_cfg', type=str, default='configs/model.yaml', help='模型配置文件路径')
    parser.add_argument('--model_ckpt', type=str, required=True, help='模型权重文件路径')
    parser.add_argument('--output_dir', type=str, default='pics/visualization', help='输出目录')
    parser.add_argument('--use_real_data', action='store_true', help='使用真实数据评估')
    parser.add_argument('--num_samples', type=int, default=50, help='样本数量')
    args = parser.parse_args()
    
    # 检查模型文件是否存在
    if not Path(args.model_ckpt).exists():
        print(f"错误: 模型文件不存在: {args.model_ckpt}")
        sys.exit(1)
    else:
        print(f"模型文件存在: {args.model_ckpt}")

    # 读取配置
    cfg = yaml.safe_load(Path(args.config).read_text())
    model_cfg = yaml.safe_load(Path(args.model_cfg).read_text())
    
    # 创建数据集
    dataset, classes = create_eval_dataset(cfg, args.use_real_data, args.num_samples)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=multitask_collate)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建模型（带配置参数）
    model = MultiTaskModel(cfg=model_cfg)
    model.to(device)

    # 加载模型权重
    ckpt = torch.load(args.model_ckpt, map_location=device)
    
    # 更灵活的权重加载
    if 'model_state' in ckpt:
        model_state = ckpt['model_state']
    else:
        model_state = ckpt  # 直接是模型状态字典
    
    try:
        # 尝试严格加载
        model.load_state_dict(model_state)
        print("模型权重加载成功（严格模式）")
    except Exception as e:
        print(f"严格加载失败: {e}，尝试非严格加载")
        # 非严格加载，只加载匹配的参数
        model_dict = model.state_dict()
        pretrained_dict = {k: v for k, v in model_state.items() 
                          if k in model_dict and model_dict[k].shape == v.shape}
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
        print(f"非严格加载成功: {len(pretrained_dict)}/{len(model_dict)} 参数加载")

    # 评估增强质量
    psnr_list = []
    ssim_list = []
    
    model.eval()
    with torch.no_grad():
        for idx, batch in enumerate(dataloader):
            # 适配不同的数据返回格式
            if len(batch) == 3:
                img_tensor, det_target, enh_target = batch
            elif len(batch) == 2:
                img_tensor, targets = batch
                # 从targets中提取增强目标
                enh_target = [t.get('enh_image', torch.zeros_like(img_tensor[i])) 
                             for i, t in enumerate(targets)]
                enh_target = torch.stack(enh_target)
            else:
                print(f"错误的数据格式: 期望2或3个元素，得到{len(batch)}个")
                continue
            
            img = img_tensor.to(device)
            out = model(img, training_mode=False)
            
            # 适配不同的输出键名
            if 'enhanced_img' in out:
                enhanced = out['enhanced_img']
            elif 'enhanced' in out:
                enhanced = out['enhanced']
            else:
                print(f"错误: 模型输出中没有找到增强图像，可用键: {out.keys()}")
                continue
            
            # 转换为图像格式
            enhanced_img = (enhanced[0].cpu().numpy().transpose(1,2,0) * 255).astype(np.uint8)
            
            # 处理增强目标
            if isinstance(enh_target, torch.Tensor):
                target_img = (enh_target[0].cpu().numpy().transpose(1,2,0) * 255).astype(np.uint8)
            else:
                # 如果没有增强目标，使用原始图像作为参考
                target_img = (img_tensor[0].cpu().numpy().transpose(1,2,0) * 255).astype(np.uint8)
            
            # 确保图像尺寸一致
            if enhanced_img.shape != target_img.shape:
                target_img = cv2.resize(target_img, (enhanced_img.shape[1], enhanced_img.shape[0]))
            
            # 计算指标
            psnr_val = compute_psnr(target_img, enhanced_img)
            ssim_val = compute_ssim(target_img, enhanced_img)
            
            psnr_list.append(psnr_val)
            ssim_list.append(ssim_val)
            
            if idx % 10 == 0:
                print(f"处理样本 {idx}/{min(len(dataset), args.num_samples)}: PSNR={psnr_val:.2f}, SSIM={ssim_val:.3f}")
            
            if idx >= args.num_samples - 1:  # 限制评估数量
                break
    
    # 输出结果
    print(f"\n=== 增强评估结果 ===")
    print(f"评估样本数: {len(psnr_list)}")
    if len(psnr_list) > 0:
        print(f"平均 PSNR: {np.mean(psnr_list):.2f} ± {np.std(psnr_list):.2f}")
        print(f"平均 SSIM: {np.mean(ssim_list):.3f} ± {np.std(ssim_list):.3f}")
        print(f"PSNR范围: [{np.min(psnr_list):.2f}, {np.max(psnr_list):.2f}]")
    else:
        print("没有有效样本进行评估")
    
    # 保存结果
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    if len(psnr_list) > 0:
        results = {
            'psnr_mean': float(np.mean(psnr_list)),
            'psnr_std': float(np.std(psnr_list)),
            'ssim_mean': float(np.mean(ssim_list)),
            'ssim_std': float(np.std(ssim_list)),
            'num_samples': len(psnr_list),
            'psnr_values': [float(x) for x in psnr_list],
            'ssim_values': [float(x) for x in ssim_list]
        }
        
        # 保存结果到文件
        result_file = output_dir / 'enhancement_evaluation.json'
        with open(result_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"评估结果已保存到: {result_file}")

if __name__ == '__main__':
    main()