# 多任务水下垃圾检测模型
>团队：华南理工大学大二学生（2024级）
>参与者：胡景裕 王康涵 林梓洋

## 项目介绍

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


## 后续发展规划





