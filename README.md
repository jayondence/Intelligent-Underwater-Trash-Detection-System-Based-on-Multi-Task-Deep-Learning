# Underwater Multi-task Trash Detection Model
> Team: South China University of Technology, Sophomores (Class of 2024)
> Contributors: Hu Jingyu, Wang Kanghan, Lin Ziyang

**Language / 语言:** [English](README.md) | [中文](docs/中文README.md)

## Table of Contents
- [Introduction](#introduction)
  - [Project Background](#project-background)
  - [Workflow](#workflow)
  - [Key Achievements & Advantages](#key-achievements--advantages)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
  - [1) Install Dependencies](#1-install-dependencies)
  - [2) Check and Adjust Configs](#2-check-and-adjust-configs)
  - [3) Run the Scripts](#3-run-the-scripts)
- [Results](#results)
- [Future Directions](#future-directions)

## Introduction
### Project Background
Underwater trash detection is an important technical challenge for marine environmental protection. Due to common underwater image issues such as color distortion, low contrast, and blur, standard object detectors often perform poorly. The common two-stage pipeline of "enhance-then-detect" has drawbacks including lower efficiency and feature mismatch. This project proposes an **end-to-end multi-task learning model** that treats image enhancement as an auxiliary task and jointly trains it with object detection to improve performance and robustness under adverse underwater conditions.

![alt text](/pics/项目展示图.jpg)

### Workflow
The project adopts a **"three models, three stages"** training framework:

| Stage | Description |
|-------|-------------|
| **1. Original Faster R-CNN** | Baseline model trained and evaluated on the TrashCan dataset to verify core detection capability. |
| **2. Independent Enhancement Pretraining** | Pretrain the enhancement branch (adapter + enhancement head) using UIEB to provide a stable starting point for the multi-task model. |
| **3. Multi-task Integrated Model** | Integrate a shared backbone (ResNet50-FPN), the detection branch (Faster R-CNN), and a pretrained enhancement branch; jointly optimize with a combined loss. The enhancement branch can be removed at inference time and incurs no extra inference cost. |

Training stages:
1. **Stage 1**: Pretrain the enhancement head (UIEB)
2. **Stage 2**: Train only the detection branch (TrashCan), with the enhancement branch frozen
3. **Stage 3**: Joint finetuning of both detection and enhancement tasks

### Key Achievements & Advantages
- ✅ **Improved detection performance**: On the TrashCan dataset, the multi-task model improves **mAP@0.5 by about 6.5%** compared with the baseline Faster R-CNN, with notable gains on medium and large objects.
- ✅ **Good enhancement quality**: Enhancement outputs show stable PSNR and SSIM improvements and visually clearer contrast and details.
- ✅ **Lightweight design**: The enhancement branch participates only during training and can be detached during inference, **adding no extra inference time or memory usage**.
- ✅ **Modular & extensible**: A hook-based design provides non-intrusive feature sharing; enhancement modules can be trained, replaced, or removed independently.

---

## Project Structure
Core directories and files

```
configs/
  ├── detection_config.py            # detection task configs (detector params, model paths, etc.)
  ├── enhancement_config.py          # enhancement task configs (bypass, losses, etc.)
  └── main_config.py                 # configs used by `main.py`

algorigm/
  ├── dataset_loader/                          # dataset loaders
  │   ├── TrashCan_loader.py         
  │   ├── UIEB_loader.py             

  ├── evaluate_tool/                           # evaluation utilities
  │   ├── enhancement_evaluate.py
  │   ├── multi_task_evaluate.py
  │   └── Original_FasterRCNN_evaluate.py
  ├── Inference/                               # inference scripts
  │   ├── enhancement_inference.py
  │   ├── multi_task_inference.py
  │   └── Original_fasterRCNN_inference.py
  ├── models/                                  # core model implementations
  │   ├── FasterRCNN/
  │   │   └── Original_FasterRCNN.py
  │   ├── Multitask_model/
  │   │   ├── enhancement_head.py
  │   │   └── multi_task_model.py
  │   └── Pretrain_enhancement_model/
  │       ├── enhancement_head.py
  │       └── independent_enhancement_model.py
  ├── train_engine/                            # trainers
  │   ├── enhancement_trainer.py
  │   ├── FasterRCNN_trainer.py
  │   └── multi_task_trainer.py
  └── utils/                                   # helper utilities
      ├── enhancement_utils.py
      ├── FasterRCNN_utils.py
      └── multitask_utils.py

data/                                          # dataset paths (TrashCan and UIEB should be downloaded separately)
  ├── TrashCan/                                # this project uses the instance-version of TrashCan
  │   └── instance_version/
  │       ├── annotations/
  │       │   ├── instances_train_trashcan.json
  │       │   └── instances_val_trashcan.json
  │       ├── train/
  │       └── val/
  └── UIEB/
      ├── raw/
      └── reference/

checkpoints/                                    # default location for weights used in evaluation/inference
  ├── enhancement_head_pretrained_best.pth
  ├── enhancement_model_best.pth
  ├── faster_rcnn_trashcan_best.pth
  ├── multi_task_faster_rcnn_best.pth
  └── enhanced_output.png

results/                                       # evaluation & inference outputs
  ├── enhancement_pretrain/
  │   └── evaluation_results/
  │       └── evaluation_result.png
  ├── fasterrcnn/
  │   └── evaluate/
  └── multitask_model/
      ├── evaluate/
      │   ├── detect_results/
      │   └── enhancement_results/
      └── inference/
          ├── inference_vid_000055_frame0000020/
          │   ├── original.jpg
          │   ├── enhanced.jpg
          │   ├── visualization.png
          │   └── results.json
          ├── inference_vid_000067_frame0000013/
          └── inference_vid_000074_frame0000045/

scripts/                             # executable scripts
  ├── run_fasterrcnn.py
  ├── run_multitask_model.py
  └── run_pretrain_enhancement.py

docs/
  ├── 多任务模型使用方法.txt
  ├── 预训练增强头使用方法.txt
  ├── 原始FasterRCNN使用方法.txt
  └── Trashcan1.0.pdf

test/
  ├── vid_000055_frame0000020.jpg
  ├── vid_000067_frame0000013.jpg
  └── vid_000074_frame0000045.jpg

pics/                                 # sample/placeholder images (currently empty)

main.py                              # quick demo runner
README.md
requirements.txt
```

## Quick Start

### (1) Install Dependencies
Python >= 3.8 (3.10 recommended)

```bash
pip install -r requirements.txt
```

### (2) Check and Adjust Configs
All configuration files are inside the `configs/` folder. `detection_config.py` and `enhancement_config.py` control various parameters for the detection and enhancement tasks (training epochs, save paths, loss weights, etc.). `main_config.py` is used by `main.py` to select and control which scripts to run.

### (3) Run the Scripts
#### Using `main.py` (recommended)
To simplify usage, we provide a `main.py` entry that orchestrates the executable scripts under `scripts/`. Use `main_config.py` to pick which script and settings to run.

Example:

```bash
python main.py
```

#### Running scripts directly
You can also run the scripts in `scripts/` directly. These scripts accept command-line arguments similar to the options available in `main_config.py`.

##### `run_fasterrcnn.py`
Key args:
- `--mode`: select `train`, `evaluate`, or `inference`
- `--model`: path to the model weights to use for evaluation/inference (defaults to `checkpoints/` saved weights)
- `--image` or `--folder`: specify an image file or folder for inference

Examples:

```bash
python scripts/run_fasterrcnn.py --mode train
python scripts/run_fasterrcnn.py --mode inference --folder test
```

##### `run_pretrain_enhancement.py`
Key args:
- `--mode`: `train`, `evaluate` or `inference`
- `--weight`: path to the pretrained enhancement weights (either full model or head)
- `--output`: output directory for inference results

Example:

```bash
python scripts/run_pretrain_enhancement.py --mode pretrain
```

##### `run_multitask_model.py`
Key args:
- `--action`: select `train`, `evaluate`, or `inference`
- `--model`: path to the multi-task model weights
- `--output`: output directory for evaluation/inference results
- `--mode`: in inference, specify `detection_only` or `enhancement_only` etc.
- `--pretrainedd-enhancement`: path to pretrained enhancement head (default under `checkpoints/`)

Examples:

```bash
python scripts/run_multitask_model.py --action train
python scripts/run_multitask_model.py --action evaluate --save_dir results/multitask_model/evaluate
python scripts/run_multitask_model.py --action inference --output results/multitask_model/inference --mode detection_only
```

## Results
### Detection Results (baseline Faster R-CNN and multi-task model)
Training setup: both models trained for 15 epochs; the multi-task model freezes the enhancement head for the first 6 epochs and then finetunes jointly. Both converge around epoch 15.

#### Baseline Faster R-CNN
![alt text](/pics/FasterRCNN损失曲线.png)
![alt text](/pics/FasterRCNN综合评估图.png)
![alt text](/pics/FasterRCNN具体指标表.png)

#### Multi-task Model
![alt text](/pics/多任务曲线图.png)
![alt text](/pics/多任务综合评估图.png)
![alt text](/pics/多任务具体指标表.png)

### Detection Performance Comparison (TrashCan dataset)
| Model | mAP@0.5 | AP@0.5:0.95 | AP_small | AP_medium | AP_large |
|-------|---------|------------|----------|-----------|---------|
| Original Faster R-CNN | 54.21% | 31.45% | 18.33% | 35.67% | 42.89% |
| Multi-task Model (this work) | **57.78%** | **33.12%** | 17.43% | **38.91%** | **46.23%** |

### Typical Class AP Changes

| Class | Baseline AP | Multi-task AP | Change |
|-------|-------------|---------------|--------|
| trash_bottle | 62.34% | 72.90% | **+10.56%** |
| trash_snack_wrapper | 48.91% | 64.00% | **+16.09%** |
| trash_net | 51.23% | 39.18% | **-12.05%** |
| trash_rope | 44.56% | 45.01% | +0.45% |

> Note: The multi-task model shows clear improvements on medium and large objects while small-object performance slightly decreases, likely because the enhancement branch emphasizes semantic feature extraction at the cost of some fine-grained details.

![alt text](/pics/多任务检测效果.png)

### Enhancement Quality (UIEB test set)
![alt text](/pics/多任务增强评估综合图.png)

| Metric | Value |
|--------|-------|
| PSNR | 16.6 dB |
| SSIM | 0.622 |
| NIQE improvement | 1.73 |
| Contrast improvement | 39.6% |

![alt text](/pics/多任务增强效果对比图.png)

> The enhanced images outperform the original inputs both visually and quantitatively, particularly in color correction and detail recovery.

---

## Future Directions

### Architecture Improvements
- Explore ViT-style backbones (e.g., Swin Transformer) to improve global context modeling.
- Introduce deformable convolutions or attention mechanisms to better handle deformed objects.
- Develop an adaptive enhancement strength module that adjusts enhancement intensity based on input quality.

### Training Strategy Improvements
- Try meta-learning or adaptive loss weighting to balance multi-task objectives.
- Introduce curriculum learning to gradually increase enhancement task difficulty.
- Investigate self-supervised pretraining to reduce dependence on paired datasets like UIEB.

### Applications & Extensions
- Extend the framework to other adverse environments (fog, night, rain/snow).
- Develop a lightweight version for mobile/edge devices (e.g., using YOLO as the detection backbone).
- Build a real-time inference pipeline supporting video streams and online enhancement+detection.

### Community & Open Source
- Release pretrained models and evaluation scripts to benefit the underwater detection community.
- Provide a web demo or API for easy user testing and integration.

---

We welcome Stars ⭐ and Forks 🍴! Please submit Issues or PRs to help improve this underwater AI detection system. 🌊🤖

> For questions or collaboration, contact us via GitHub Issues or email.
