# Multi-task Underwater Debris Detection and Enhancement

Updated project README describing the current repository structure, available scripts, configuration layout, and evaluation & visualization resources. This document is intended for use on GitHub as the main project landing page.

## Overview

This repository implements a PyTorch-based multi-task system for underwater debris detection and image enhancement. Detection and enhancement are trained in a collaborative framework to improve downstream performance in challenging underwater conditions.

This README reflects the current state of the repository (Structure-improve branch) and documents additions made after the original baseline, including configuration refinements, extra scripts for experiment management, a smoke test utility, and a visualization/analysis document.

## Highlights of changes (compared to original baseline)

- Configuration files were refined and split for clearer responsibilities: `configs/data.yaml`, `configs/train.yaml`, `configs/model.yaml`, `configs/detect_eval.yaml`, and `configs/experiment.yaml`.
- A `config_loader.py` helper centralizes configuration parsing and merging.
- Additional scripts were added for training, evaluation and experiment management: `scripts/train_improved.py`, `scripts/experiment_manager.py`, and `scripts/smoke_test.py` alongside existing `train_multitask.py`, `eval_detection.py`, and `eval_enhance.py`.
- A project-level visualization/analysis document `可视化分析.txt` (Chinese) was added to define recommended evaluation plots and interpretation (dashboard, PR curves, PSNR/SSIM analysis).
- The `dataset/` directory is organized into dataset versions (`instance_version/`, `material_version/`) and an `original_data/annotations/` collection of per-frame JSON annotations.
- A trained checkpoint `checkpoints/best_model.pth` is present in the repository (saved best model from experiments).
- Utility modules under `utils/` contain checkpointing, evaluation metrics, experiment logging, and training helper functions that have been refactored to support multi-task workflows.

## Repository layout (current)

Key folders and files:

```
configs/
  ├── data.yaml            # dataset paths & splits
  ├── train.yaml           # training hyperparameters
  ├── model.yaml           # model architecture parameters
  ├── detect_eval.yaml     # detection evaluation settings
  └── experiment.yaml      # Integrated settings for all experiments

datasets/
  ├── instance_version/
  ├── material_version/
  └── original_data/annotations/

models/
  ├── backbone/
  ├── detector/
  ├── enhancer/
  └── multitask_model/

losses/
  └── multitask_loss.py

engines/
  └── trainer.py

utils/
  ├── checkpoint.py
  ├── config.py
  ├── evaluation.py
  ├── experiment.py
  ├── logging.py
  └── training.py

scripts/
  ├── train_multitask.py
  ├── train_improved.py
  ├── eval_detection.py
  ├── eval_enhance.py
  ├── evaluate_unified.py
  ├── experiment_manager.py
  └── smoke_test.py

checkpoints/
  └── best_model.pth

可视化分析.txt            # evaluation & visualization design and interpretation
README.md
requirements.txt
```

## Quick start

Prerequisites: Python 3.8+ (3.10 recommended), PyTorch compatible with your CUDA/CPU environment.

Install dependencies and develop mode:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Run a basic training session (default configs):

```bash
python scripts/train_multitask.py
```

Run the improved training entry (uses enhanced training utilities and experiment management):

```bash
# Directly use the improved training entry
python scripts/train_improved.py 

# Or use with old methods to load a specific config file
python scripts/train_improved.py ----use-old-config --config configs/train.yaml
```

Evaluate detection performance:

```bash
python scripts/eval_detection.py --model_ckpt checkpoints/best_model.pth
```

Evaluate enhancement quality:

```bash
python scripts/eval_enhance.py --model_ckpt checkpoints/best_model.pth
```

Evaluate by unitied script:
```bash
python scripts/evaluate_unified.py --model_ckpt checkpoints/best_model.pth

# Set the eval mode('detection', 'enhancement', 'both')
python scripts/evaluate_unified.py --model_ckpt checkpoints/best_model.pth --eval_mode both
```

## Configuration

All runtime, dataset and model parameters are driven by files in `configs/`. Use `configs/experiment.yaml` to configure experiment-level details such as checkpoint frequency, logging, and output directories. `config_loader.py` provides helpers to merge CLI arguments with YAML files.

When reproducing an experiment, record the config files you used and the exact checkpoint from `checkpoints/`.

## Data organization

The `dataset/` directory contains multiple organized dataset versions used during experiments:

- `instance_version/` — Instance-level dataset variants and COCO-style annotations.
- `material_version/` — Alternative dataset partitions or augmentations.
- `original_data/annotations/` — Raw per-frame JSON annotations gathered from the source data.

Specify which dataset version to use via `configs/data.yaml`.

## Evaluation & visualization

The document `可视化分析.txt` describes recommended plots and evaluation dashboards to interpret detection and enhancement metrics (Precision/Recall/F1/AP for detection; PSNR/SSIM for enhancement). It is recommended to implement a small visualization script (for example `scripts/visualize_metrics.py`) that consumes the evaluation outputs and generates the figures described in that document.

## Reproducibility & checkpoints

Saved model weights are available in `checkpoints/`. Each checkpoint should be accompanied by the configs used to produce it. If you add new checkpoints, update `configs/experiment.yaml` and commit metadata (experiment id, short description) to the `experiments/` folder.

## Suggested next steps (for contributors)

1. Add a `CHANGELOG.md` or GitHub releases notes documenting major changes on `Structure-improve` branch.
2. Implement a `scripts/visualize_metrics.py` that follows the analysis in `可视化分析.txt` and outputs PNG/JSON artifacts under `pics/visualization`.
3. Add a minimal GitHub Actions workflow that runs `scripts/smoke_test.py` to validate environment and basic pipeline on PRs.

## License

This project is provided for educational and research purposes. See `LICENSE` for details if included.

---

If you want, I can update this README further (add badges, example outputs, or a short demo GIF) or directly implement the visualization script and a minimal CI workflow.

