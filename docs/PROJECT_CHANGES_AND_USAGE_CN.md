## 项目修改汇总与使用说明（中文）

本文档面向刚接触本仓库的开发合作者，简洁且全面地说明：
1) 本次已完成的主要修改与“修改前/修改后”对比；
2) `scripts/` 下各脚本的用途与使用方式（含配置组织与命令行参数示例）；
3) 如何查看与管理每次实验的结果（`experiments/` 目录约定）；
4) 如何理解与解读得到的可视化评估图（基于 `可视化分析.txt` 的整理）。

---

## 1. 已做改动一览（与修改前的对比）

总体说明：仓库在原来的基础上完成了配置拆分与精化、脚本集扩展、数据版本化整理、可视化评估规范补充以及工具模块（`utils/`）的重构，目标是提升可复现性、可维护性与实验管理能力。

- 配置（changes）
  - 修改前：README 中描述为少量配置文件（如 `data.yaml`、`train.yaml`、`model.yaml`、`eval.yaml`）。
  - 修改后：配置被细化与职责分离，新增/保留的主要文件包括：
    - `configs/data.yaml`：数据路径与分割配置；
    - `configs/train.yaml`：训练超参数；
    - `configs/model.yaml`：模型结构参数；
    - `configs/detect_eval.yaml`：用于检测评估的专用配置；
    - `configs/experiment.yaml`：统一上述配置且兼容实验管理（日志、checkpoint 策略、输出目录）;
    - `configs/config_loader.py`：集中加载与合并配置的辅助模块。

- 脚本（changes）
  - 修改前：README 示例包括 `train_multitask.py`、`eval_detection.py`、`eval_enhance.py` 等基础脚本。
  - 修改后：脚本集扩展，新增或完善：
    - `scripts/train_improved.py`：改进训练入口，支持更完整的实验记录与参数控制；
    - `scripts/experiment_manager.py`：实验管理工具，便于启动/列举/归档实验；
    - `scripts/evaluate_unified.py`：可能的联合评估入口（检测+增强）；
    - 其他评估与训练脚本同样保留并与新配置兼容。

- 数据与注释（changes）
  - 修改前：较为单一的数据目录说明。
  - 修改后：数据被版本化管理，目录示例：
    - `dataset/instance_version/`、`dataset/material_version/`：不同数据切分或增强版本；
    - `dataset/original_data/annotations/`：逐帧 JSON 原始注释集合。

- 可视化与评估规范（changes）
  - 新增 `可视化分析.txt`：系统化地定义了多张评估图、指标阈值与解读方法（见第4部分）。

- 实验与检查点
  - `checkpoints/best_model.pth`：仓库中存在训练得到的最佳权重示例；
  - 新增 `experiments/` 下的结构用于存放实验输出（见第3部分）。

---

## 2. `scripts/` 下脚本使用说明（配置与命令行）

概念说明：所有脚本均通过配置文件驱动（YAML），并可通过命令行参数覆写关键字段。通用使用流程如下：

1. 准备配置文件
   - 基本做法：在 `configs/` 下选择或复制一套配置（例如 `configs/train.yaml`、`configs/model.yaml`、`configs/data.yaml`、`configs/experiment.yaml`）并按需修改；
   - 推荐：把用于某次实验的配置打包到 `experiments/<exp_id>/config/` 以便复现。

2. 常见脚本及示例命令
   - 训练（基础入口）：

     ```bash
     python scripts/train_multitask.py --config configs/train.yaml
     ```

     - 作用：以默认或指定的训练配置启动多任务训练；
     - 常用参数：`--config`（训练配置文件），`--device`（GPU/CPU），`--seed`（随机种子），`--resume`（指定 checkpoint 路径）。

   - 改进训练（更强的实验记录/管理）：

     ```bash
     python scripts/train_improved.py --config configs/train.yaml --exp_dir experiments/exp001
     ```

     - 作用：与 `train_multitask.py` 类似，但集成 `experiment_manager` 功能，如自动创建实验目录、保存合并后的配置、日志记录等；
     - 常用参数：`--use-old-config`（使用旧配置结构）；`-old-config`（旧配置文件路径）；

   - 检测评估：

     ```bash
     python scripts/eval_detection.py --model_ckpt checkpoints/best_model.pth --config configs/detect_eval.yaml
     ```

     - 作用：运行检测评估流程并输出 PR 曲线、mAP 等指标；
     - 常用参数：`--model_ckpt`（模型权重），`--out_dir`（评估输出目录）。

   - 增强评估：

     ```bash
     python scripts/eval_enhance.py --model_ckpt checkpoints/best_model.pth --out_dir experiments/exp001/enhance_eval
     ```

   - 联合评估/可视化：

     ```bash
     python scripts/evaluate_unified.py --model_ckpt checkpoints/best_model.pth
     ```
   - 作用：运行联合评估/可视化流程（评估源代码封装在工具函数中）；
     - 常用参数：`--model_ckpt`（模型权重），`--eval_mode`（评估模式）。

---

## 3. 如何查看每个实验的结果（`experiments/` 目录约定）

仓库中的 `experiments/` 目录用于存放按实验组织的输出。按约定，每次实验应包含一个顶层实验 ID 文件夹并区分为train和eval实验（例如 `experiments/test/train/...`），并按下列子目录组织：

- `experiments/<exp_id>/checkpoints/`：训练过程中保存的模型权重（如 `best_model.pth`, `epoch_*.pth`）；
- `experiments/<exp_id>/.log`：训练与评估的日志（TensorBoard、文本日志、运行输出）；
- `experiments/<exp_id>/configs/`: 存放实验配置文件，包括模型参数、数据集参数等；
- `experiments/<exp_id>/visualization/`：后处理绘图（仪表盘、雷达图、箱线图等文件）。
- 训练或评估的指标结果(以json格式呈现)

查看步骤（建议）：
1. 打开实验的 `configs/` 查看用到的确切参数；
2. 检查 log文件了解脚本运行过程；
3. 在 `visualization/` 查看可视化结果；
4. 查看json文件可检查更细节的实验信息
5. 可快捷打包转移或清理任意一次实验的数据

---

## 4. 如何理解与解读可视化评估结果（基于 `可视化分析.txt`）

下面归纳了 `可视化分析.txt` 中的核心观点，便于快速解读得到的图表：

1) 综合评估仪表盘（comprehensive_report.png）
   - 左侧检测条：显示 Precision、Recall、F1、AP 等；右侧增强条：显示 PSNR、SSIM；
   - 评判参考：
     - 检测优秀：Precision>0.8, Recall>0.7, F1>0.75；
     - 增强优秀：PSNR>30dB, SSIM>0.9；
   - 用途：快速判断模型在两个任务上的整体表现及是否需要优化某一任务。

2) 检测评估矩阵（四象限）
   - 雷达图：展示多个检测指标的分布，凹陷方向表示短板；
   - 状态条形图：TP/FP/FN 分布，关注 FP 与 FN 的比重，理想为 TP >> FP 且 FN ≈ 0；
   - PR 曲线：曲线越靠近右上角越好，曲线下的面积（AUC）越大越优；
   - 指标表：关注 Precision (>0.7)、Recall (>0.6)、F1 (>0.65) 的阈值（水下任务较难）。

3) 增强评估矩阵（四象限）
   - PSNR-SSIM 分布：双 Y 轴显示样本级别的 PSNR 与 SSIM；
   - 箱线图：展示 PSNR/SSIM 的统计分布，箱体紧说明稳定性好；
   - 指标表：提供 Mean±Std、Best 单样本指标；稳定性判定以标准差占平均值的比例（<10% 高稳定）。
   - 散点图：查看两指标是否正相关（沿对角线分布表明同步改善）。

4) 专业性能等级（用于版本比对与决策）
   - 检测 A/B/C/D 分级（例如 A: Precision>0.8, Recall>0.75）；
   - 增强 A/B/C/D 分级（例如 A: PSNR>32dB, SSIM>0.92）；
   - 用途：给出量化的判定标准，便于对比不同模型版本或训练配置。

---

## 常见问题与建议

- 每次实验都保存完整的 `configs/` 到 `experiments/<exp_id>/configs/`，确保可重现；
- 优先实现 `scripts/visualize_metrics.py` 把 `可视化分析.txt` 中的图表标准化输出为 PNG/JSON，放到 `experiments/<exp_id>/visualization/`；
- 在 PR 或 Release 中附上 `experiments/` 中代表性实验的可视化图与关键指标，方便评审与发布。

---

