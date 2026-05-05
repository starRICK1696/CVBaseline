# FairFace Race Classification - Baseline Project

A computer vision system for classifying human faces into 7 race categories using the FairFace dataset.

## Project Overview

This project implements a baseline race classification system following engineering best practices for CV projects. The system is designed for demographic analysis and fairness auditing purposes.

### Task Description
- **Input**: RGB face images
- **Output**: Race classification (7 classes: White, Black, Indian, East Asian, Southeast Asian, Middle Eastern, Latino)
- **Dataset**: FairFace (108,501 images with balanced race distribution)

## Project Structure

```
project/
├── README.md                 # This file
├── PROJECT_PASSPORT.md       # Task formalization document
├── data/                     # Raw data storage
├── splits/                   # Train/val/test split definitions
├── configs/                  # Experiment configurations
│   └── baseline.yaml         # Baseline experiment config
├── src/                      # Source code
│   ├── data/                 # Data loading utilities
│   │   ├── __init__.py
│   │   └── dataset.py
│   ├── models/               # Model architectures
│   │   ├── __init__.py
│   │   └── classifier.py
│   ├── utils/                # Utility functions
│   │   ├── __init__.py
│   │   ├── metrics.py
│   │   └── visualization.py
│   ├── train.py              # Training script
│   ├── evaluate.py           # Evaluation script
│   ├── analyze_thresholds.py # Threshold analysis
│   ├── stress_test.py        # Stress testing utilities
│   └── error_analysis.py     # Error analysis utilities
├── runs/                     # Experiment outputs
│   └── baseline/             # Baseline experiment results
└── reports/                  # Analysis reports
    ├── figures/              # Generated plots
    └── error_cases/          # Error case examples
```

## Installation

### Requirements
- python3 3.8+
- PyTorch 2.0+
- torchvision
- datasets (HuggingFace)
- Pillow
- numpy
- pandas
- matplotlib
- seaborn
- scikit-learn
- PyYAML
- tqdm

### Setup

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install torch torchvision datasets pillow numpy pandas matplotlib seaborn scikit-learn pyyaml tqdm

# Verify installation
python3 -c "import torch; import datasets; print('Setup complete!')"
```

## Usage

### Training Baseline Model

```bash
# Train with default configuration
python3 src/train.py --config configs/baseline.yaml

# Train with custom parameters
python3 src/train.py --config configs/baseline.yaml --epochs 20 --batch_size 64
```

### Evaluation

```bash
# Evaluate trained model
python3 src/evaluate.py --config configs/baseline.yaml --checkpoint runs/baseline/best_model.pth
```

### Threshold Analysis

```bash
# Run threshold sweep analysis
python3 src/analyze_thresholds.py --config configs/baseline.yaml --checkpoint runs/baseline/best_model.pth
```

### Stress Testing

```bash
# Run stress tests with various perturbations
python3 src/stress_test.py --config configs/baseline.yaml --checkpoint runs/baseline/best_model.pth
```

### Error Analysis

```bash
# Generate error analysis report
python3 src/error_analysis.py --config configs/baseline.yaml --checkpoint runs/baseline/best_model.pth
```

## Reproducibility

All experiments are designed to be reproducible:

1. **Fixed random seeds**: Set in configuration file
2. **Deterministic operations**: Enabled where possible
3. **Version tracking**: Dependencies pinned in requirements.txt
4. **Configuration files**: All parameters externalized

To reproduce baseline results:
```bash
python3 src/train.py --config configs/baseline.yaml --seed 42
```

## Baseline Results

| Metric | Value |
|--------|-------|
| Overall Accuracy | TBD |
| Macro F1 | TBD |
| Per-class Accuracy (min) | TBD |
| Per-class Accuracy (max) | TBD |
| ECE (Calibration Error) | TBD |

*Results will be updated after baseline training*

## Reports

- [`PROJECT_PASSPORT.md`](PROJECT_PASSPORT.md) - Task formalization
- [`reports/baseline_analysis.md`](reports/baseline_analysis.md) - Baseline interpretation
- [`reports/data_audit.md`](reports/data_audit.md) - Data and protocol audit
- [`reports/stress_test_report.md`](reports/stress_test_report.md) - Stress testing results
- [`reports/error_analysis.md`](reports/error_analysis.md) - Error structure analysis

## License

This project is for educational purposes only.

## References

- FairFace Dataset: [Paper](https://arxiv.org/abs/1908.04913) | [Dataset](https://huggingface.co/datasets/nateraw/fairface)
