# 多任务水下垃圾检测模型
>团队：华南理工大学大二学生（2024级）
>参与者：胡景裕 王康涵 林梓洋

**语言 / Language:** [中文](中文README.md) | [English](../README.md)

## 目录
- [简介](#简介)
  - [项目背景](#项目背景)
  - [项目工作流程](#项目工作流程)
  - [项目主要成果与优势](#项目主要成果与优势)
- [项目结构](#项目结构)
- [快速开始](#快速开始)
  - [（1）安装依赖](#（1）安装依赖)
  - [（2）检查和调整配置文件](#（2）检查和调整配置文件)
  - [（3）使用脚本快速体验](#（3）使用脚本快速体验)
- [我们的成果展示](#我们的成果展示)
- [后续发展规划](#后续发展规划)

## 简介
### 项目背景
水下垃圾检测是海洋环境保护中的重要技术挑战，但由于水下图像普遍存在颜色失真、低对比度、模糊等问题，传统目标检测模型在此类数据上表现不佳。现有的“先增强后检测”两阶段方案存在效率低、特征不匹配等问题。本项目提出了一种**端到端的多任务学习模型**，将图像增强作为辅助任务，与目标检测任务协同训练，以提升模型在恶劣水下环境中的检测性能与鲁棒性。
![alt text](/pics/Project_show.jpg)

### 项目工作流程
本项目采用 **“三模型、三阶段”** 的训练框架：

| 模型阶段 | 说明 |
|----------|------|
| **1. 原始 Faster R-CNN** | 作为基线模型，在 TrashCan 数据集上训练与评估，验证基础检测能力。 |
| **2. 独立增强模型预训练** | 使用 UIEB 数据集预训练增强分支（含适配器与增强头），为多任务模型提供稳定的增强起点。 |
| **3. 多任务集成模型** | 融合共享骨干网络（ResNet50-FPN）、检测分支（Faster R-CNN）与预训练的增强分支，通过联合损失进行端到端训练。增强分支在推理时可剥离，不增加计算负担。 |

**训练流程**：
1. **阶段一**：预训练增强头（UIEB 数据集）
2. **阶段二**：仅训练检测分支（TrashCan 数据集，增强分支冻结）
3. **阶段三**：联合微调，同时优化检测与增强任务

### 项目主要成果与优势
- ✅ **检测性能提升**：在 TrashCan 数据集上，多任务模型相比基线 Faster R-CNN 在 **mAP@0.5 上提升约 6.5%**，对中等与大尺寸目标检测效果显著改善。
- ✅ **增强质量良好**：增强分支输出图像在 PSNR、SSIM 等指标上表现稳定，视觉清晰度与对比度明显改善。
- ✅ **轻量化设计**：增强分支仅在训练时参与，推理时可完全剥离，**不增加额外推理时间与显存占用**。
- ✅ **模块化与可扩展**：采用 Hook 机制实现非侵入式特征共享，增强模块可独立训练、替换或移除，便于后续扩展与优化。

---

## 项目结构
核心目录和文件

```
configs/
  ├── detection_config.py            # 检测任务配置（检测函数参数、模型路径等）
  ├── enhancement_config.py          # 增强任务配置（高清旁路、损失等）
  └── main_config.py                 # 使用 `main.py` 时的参数配置

algorigm/
  ├── dataset_loader/                          # 数据集加载器
  │   ├── TrashCan_loader.py         
  │   ├── UIEB_loader.py             

  ├── evaluate_tool/                           # 评估工具
  │   ├── enhancement_evaluate.py
  │   ├── multi_task_evaluate.py
  │   └── Original_FasterRCNN_evaluate.py
  ├── Inference/                               # 推理程序
  │   ├── enhancement_inference.py
  │   ├── multi_task_inference.py
  │   └── Original_fasterRCNN_inference.py
  ├── models/                                  # 核心模型设计
  │   ├── FasterRCNN/
  │   │   └── Original_FasterRCNN.py
  │   ├── Multitask_model/
  │   │   ├── enhancement_head.py
  │   │   └── multi_task_model.py
  │   └── Pretrain_enhancement_model/
  │       ├── enhancement_head.py
  │       └── independent_enhancement_model.py
  ├── train_engine/                            # 训练器
  │   ├── enhancement_trainer.py
  │   ├── FasterRCNN_trainer.py
  │   └── multi_task_trainer.py
  └── utils/                                   # 工具函数
      ├── enhancement_utils.py
      ├── FasterRCNN_utils.py
      └── multitask_utils.py

data/                                          # 数据集路径（TrashCan和UIEB公开数据集需自行下载）
  ├── TrashCan/                                # 该项目以TrashCan的instance版本为标准
  │   └── instance_version/
  │       ├── annotations/
  │       │   ├── instances_train_trashcan.json
  │       │   └── instances_val_trashcan.json
  │       ├── train/
  │       └── val/
  └── UIEB/
      ├── raw/
      └── reference/

checkpoints/                                    # 评估和推理时默认的权重存储位置
  ├── enhancement_head_pretrained_best.pth
  ├── enhancement_model_best.pth
  ├── faster_rcnn_trashcan_best.pth
  ├── multi_task_faster_rcnn_best.pth


results/                                       # 评估和推理分析结果存放路径
  ├── enhancement_pretrain/
  │   └── evaluation_results/
  │       └── evaluation_result.png
  ├── fasterrcnn/
  │   └── evaluate    
  │       
  └── multitask_model/
      ├── evaluate/
      │   ├── detect_results/
      │   └── enhancement_results/
      └── inference/

scripts/                             # 可执行脚本
  ├── run_fasterrcnn.py
  ├── run_multitask_model.py
  └── run_pretrain_enhancement.py

main.py                              # 快速体验 demo
READAME.md
requirements.txt
```

## 快速开始

### （1）安装依赖
python解释器版本>=3.8（建议3.10）

```python

pip install -r requirements.txt

```
### （2）检查和调整配置文件
在configs下放置了所有配置文件。detection_config和enhancement_config分别控制了多个与检测和增强任务相关的所有参数，建议自行调节训练轮数，保存路径等常规配置项。main_config与main脚本的使用有关，下面将介绍如何使用这个配置文件。


### （3）使用脚本快速体验
#### 使用main脚本（建议）
为了方便直接体验和使用我们的项目成果，我们将所有可运行脚本的主程序和参数配置集成到了一个main脚本和一个main_config配置文件中。

main脚本通过直接调用scripts/下的3个可执行脚本来启动所有项目内容。你可以通过main_config来控制使用哪一个可执行脚本，并在对应的
脚本配置中调整其配置参数。

完成配置后，你只需要运行下列代码即可快速体验或快速测试不同配置的效果：
```python

python main.py

```

#### 通过单独的可执行文件进行体验
如果你不想用main脚本，也可以直接使用scripts/下的脚本逐一体验。单独的script脚本不使用配置文件控制输入参数，而是
使用命令行带参数输入的方式，使用的参数和main_config中的配置内容完全相同。

##### run_fasterrcnn.py
重要参数：
> --mode: 选择训练，评估或推理模式
> --model: 指定评估和推理模式下所使用的模型路径（默认为checkpoints下自动保存的路径）
> --image 或 --folder: 指定推理模式下要进行检测的单张图片或放置目标图片的文件夹的路径

使用示例：
```python

python scripts/run_fasterrcnn --mode train #训练fasterrcnn模型

python scripts/run_fasterrcnn --mode inference --folder test

```

##### run_pretrain_enhancement.py
重要参数：
> --mode: 选择训练，评估或推理模式
> --weight: 指定评估和推理模式下所使用的模型路径（完整预训练增强模型或仅增强头均可）
> --output: 指定推理推理模式的输出目录

使用示例：
```python

python scripts/run_pretrain_enhancement.py --mode pretrain #预训练增强头模型

```

##### run_multitask_model.py
重要参数：
> --action: 选择训练，评估或推理模式
> --model: 指定评估和推理模式下所使用的多任务模型路径
> --output: 指定评估和推理模式的输出目录
> --mode: 推理模式下指定完成检测或增强任务
> --pretrainedd-enhancement:指定要使用的预训练增强头权重路径（默认在checkpoints/下）

使用示例：
```python

python scripts/run_multitask_model.py --action train #训练多任务模型

python scripts/run_multitask_model.py --action evaluate --save_dir results/multitask_model/evaluate # 评估模型

python scripts/run_multitask_model.py --action inference --output results/multitask_model/inference --mode detection_only #使用模型只做检测推理

```

## 我们的成果展示
### 检测任务效果（基线fasterrcnn和多任务模型）
训练配置：两个模型均训练15轮，其中多任务模型前6轮冻结增强头。两者最终均在第15轮基本收敛。


#### 基线fasterrcnn
![alt text](/pics/FasterRCNN_loss.png)
![alt text](/pics/FasterRCNN_comprehensive.png)
![alt text](/pics/FasterRCNN_detailed_metricxs.png)

#### 多任务模型
![alt text](/pics/multi_loss.png)
![alt text](/pics/multi_comprehensive.png)
![alt text](/pics/multi_detailed_metrics.png)

### 检测性能对比（TrashCan 数据集
| 模型 | mAP@0.5 | AP@0.5:0.95 | AP_small | AP_medium | AP_large |
|------|---------|-------------|----------|-----------|----------|
| 原始 Faster R-CNN | 54.21% | 31.45% | 18.33% | 35.67% | 42.89% |
| 多任务模型（本系统） | **57.78%** | **33.12%** | 17.43% | **38.91%** | **46.23%** |

### 典型类别 AP 变化

| 类别 | 基线 AP | 多任务 AP | 变化 |
|------|---------|-----------|------|
| trash_bottle | 62.34% | 72.90% | **+10.56%** |
| trash_snack_wrapper | 48.91% | 64.00% | **+16.09%** |
| trash_net | 51.23% | 39.18% | **-12.05%** |
| trash_rope | 44.56% | 45.01% | +0.45% |

> 注：多任务模型在**中等与大尺寸目标**上提升明显，**小目标检测**略有下降，主要原因是增强器倾向于提高共享编码对图像语义信息的提取，但同时也容易**丢失了精细的细节特征**。

![alt text](/pics/multi_comparision.png)

### 多任务模型增强质量评估（UIEB 测试集）
![alt text](/pics/multi_enhancement_evaluation.png)

| 指标 | 数值 |
|------|------|
| PSNR | 16.6 dB |
| SSIM | 0.622 |
| NIQE 改进值 | 1.73 |
| 对比度提升 | 39.6% |

![alt text](/pics/multi_enhancement_comparision.png)

> 增强图像在视觉效果与指标上均优于原始输入，尤其在颜色校正与细节恢复方面表现突出。

---

## 后续发展规划

### 架构优化
- 探索 **Swin-Transformer** 等视觉 Transformer 骨干网络，提升全局上下文建模能力。
- 引入 **可变形卷积** 或 **注意力机制**，增强模型对形变目标的适应性。
- 开发 **动态增强强度模块**，根据输入图像质量自适应调整增强强度。

### 训练策略改进
- 尝试 **元学习** 或 **自适应损失权重调整**，优化多任务平衡。
- 引入 **课程学习**，逐步提升增强任务难度，提升模型泛化能力。
- 探索 **自监督预训练**，减少对成对数据（UIEB）的依赖。

### 应用扩展
- 将框架扩展至 **其他恶劣环境**（如雾天、夜间、雨雪等）的目标检测任务。
- 开发 **轻量化版本**，适配移动端或边缘设备（如开发以YOLO为检测架构的多任务模型）。
- 构建 **实时推理 Pipeline**，支持视频流输入与在线增强检测。

### 社区与开源
- 公开发布 **预训练模型** 与 **评估脚本**，推动水下检测社区发展。
- 提供 **Web Demo** 或 **API 接口**，方便用户快速体验与集成。

---

欢迎 Star ⭐ 与 Fork 🍴 本项目，也期待您提出 Issue 或 PR，共同完善这个面向水下环保的 AI 检测系统！🌊🤖

> 如有疑问或合作意向，可通过 GitHub Issues 或邮件联系我们。



