# Multi-task Underwater Debris Detection and Enhancement System

![](pics/instruction/example.png)

## Table of Contents
- [Project Overview](#project-overview)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
  - [Setup Environment](#setup-environment)
  - [Download Dataset](#download-dataset)
  - [Train Model](#train-model)
  - [Evaluate Model](#evaluate-model)
- [Data Preparation](#data-preparation)
- [Configuration Management](#configuration-management)
  - [Training Configuration](#training-configuration)
  - [Model Architecture](#model-architecture)
  - [Evaluation Parameters](#evaluation-parameters)
- [Technical Architecture](#technical-architecture)
  - [Multi-task Learning Framework](#multi-task-learning-framework)
  - [Core Components](#core-components)
  - [Optimization Strategy](#optimization-strategy)
- [Performance Characteristics](#performance-characteristics)
- [Advanced Usage](#advanced-usage)
- [License](#license)

---

## Project Overview

A sophisticated PyTorch-based multi-task learning framework designed for simultaneous underwater object detection and image enhancement. This system addresses the challenges of underwater computer vision through a collaborative learning approach that improves both detection accuracy and image quality.

## Project Structure

```text
Mutitaskmodel/
├── configs/                   # Configuration management
│ ├── data.yaml                # Dataset paths and parameters
│ ├── model.yaml               # Model architecture configuration
│ ├── train.yaml               # Training hyperparameters
│ └── eval.yaml                # Evaluation-specific settings
├── data/                      # Data handling modules
│ └── multitask_dataset.py     # Multi-task dataset implementation
├── models/                    # Neural network components
│ ├── backbone/                # Feature extraction networks
│ ├── detector/                # Object detection heads
│ ├── enhancer/                # Image enhancement modules
│ └── multitask_model/         # Multi-task integration
├── losses/                    # Loss function implementations
│ └── multitask_loss.py        # Multi-task optimization objectives
├── engines/                   # Training and inference engines
│ └── trainer.py               # Training loop and validation
├── scripts/                   # Execution entry points
│ ├── train_multitask.py       # Main training script
│ ├── eval_detection.py        # Detection performance evaluation
│ ├── eval_enhance.py          # Enhancement quality evaluation
│ └── smoke_test.py            # System validation
├── checkpoints/               # Model weight storage
├── pics/visualization/        # Output visualizations
└── requirements.txt           # Python dependencies
```

## Quick Start

### Setup Environment

```bash
# python environment
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# conda environment
conda create -n multitask python=3.10
conda activate multitask
pip install -r requirements.txt
pip install -e .
```

### Download Dataset

```bash
# Download dataset from the website to the current directory
wget https://example.com/dataset.zip

# Unzip dataset to the dataset directory
unzip dataset.zip -d dataset/
```

### Train Model

```bash
# Basic training with default configuration
python scripts/train_multitask.py

# Training with custom configuration
python scripts/train_multitask.py --config configs/custom_train.yaml
```

### Evaluate Model

```bash
# Comprehensive detection evaluation
python scripts/eval_detection.py --model_ckpt checkpoints/best.pth --use_real_data

# Enhancement quality assessment
python scripts/eval_enhance.py --model_ckpt checkpoints/latest.pth --use_real_data

# Custom evaluation parameters
python scripts/eval_detection.py --model_ckpt checkpoints/best.pth --eval_cfg configs/eval.yaml
```

## Data Preparation

The system supports both real and synthetic data:

- **Real Data**: Configure dataset paths in configs/data.yaml
- **Synthetic Data**: Automatically generated when real data is unavailable

## Configuration Management

### Training Configuration (configs/train.yaml)

Control training behavior through:

- **Training Schedule**: Epochs, batch size, learning rate schedules
- **Optimization**: Optimizer selection, weight decay, gradient clipping
- **Checkpointing**: Save intervals, best model tracking
- **Monitoring**: Logging frequency, metric tracking

### Model Architecture (configs/model.yaml)

Architectural parameters include:

- **Backbone Configuration**: Feature extractor dimensions, normalization
- **Detection Head**: Anchor settings, feature pyramid design
- **Enhancement Module**: Network depth, residual connections
- **Multi-task Weights**: Loss balancing, task prioritization

### Evaluation Parameters (configs/eval.yaml)

Fine-tune evaluation metrics:

- **Detection Thresholds**: Confidence thresholds, NMS parameters
- **Quality Metrics**: IoU thresholds, PR curve generation
- **Visualization**: Sample selection, output formatting

## Technical Architecture

### Multi-task Learning Framework

The system implements a sophisticated multi-task architecture where detection and enhancement tasks share feature representations while maintaining task-specific processing streams. This approach enables synergistic learning where image enhancement improves detection quality and detection feedback guides enhancement focus.

### Core Components

#### Feature Extraction Backbone

- Lightweight CNN architecture optimized for underwater imagery
- Multi-scale feature extraction with skip connections
- Configurable depth and width parameters

#### Collaborative Detection Head

- Anchor-free detection with Gaussian heatmap prediction
- Multi-scale feature fusion with attention mechanisms
- Integrated non-maximum suppression for post-processing

#### Adaptive Enhancement Module

- U-Net based architecture with residual connections
- Underwater-specific enhancement targets (color correction, contrast enhancement)
- Detection-guided enhancement focusing on target regions

### Optimization Strategy

#### Multi-objective Loss Function

- Focal Loss for handling detection sample imbalance
- Perceptual loss for enhancement quality preservation
- Feature consistency loss for task collaboration
- Dynamic weight adjustment based on training progress

#### Training Methodology

- Progressive curriculum learning from simple to complex samples
- Gradient balancing between detection and enhancement tasks
- Automated hyperparameter tuning support

## Performance Characteristics

### Detection Capabilities

- Multi-class underwater debris recognition
- Robust performance across varying water conditions
- Real-time inference optimization support

### Enhancement Quality

- Color correction for underwater color distortion
- Contrast enhancement for improved visibility
- Noise reduction while preserving structural details

### Evaluation Metrics

- **Detection**: Precision-Recall curves, mAP, F1-score
- **Enhancement**: PSNR, SSIM, underwater image quality measures
- **Efficiency**: Inference speed, memory footprint, scalability

## Advanced Usage

### Custom Dataset Integration

Implement custom datasets by extending the MultiTaskDataset class and updating configuration files to specify data paths and annotation formats.

### Model Architecture Customization

Modify individual components (backbone, detector, enhancer) through configuration files or by implementing custom modules following the established interfaces.

### Hyperparameter Optimization

Utilize the configuration system to perform systematic hyperparameter searches, with built-in support for experiment tracking and result comparison.

## License

This project is provided for educational and research purposes. Please cite appropriately if used in academic work.
