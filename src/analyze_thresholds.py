"""
Threshold Analysis Script

This script implements threshold sweep analysis for the race classification model,
computing metrics at various operating points and generating threshold-dependent
visualizations as required by Seminar 4.
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset import get_dataloaders, RACE_CLASSES
from src.models.classifier import RaceClassifier, create_model, load_checkpoint
from src.utils.metrics import compute_threshold_sweep, compute_calibration_metrics
from src.utils.visualization import (
    plot_metrics_vs_threshold,
    plot_risk_vs_threshold,
    plot_roc_curve,
    plot_precision_recall_curve
)


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def get_device() -> torch.device:
    """Get available device."""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def get_predictions(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Get model predictions and labels.
    
    Args:
        model: Trained model
        data_loader: Data loader
        device: Device to use
        
    Returns:
        Tuple of (labels, probabilities)
    """
    model.eval()
    
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels, _ in tqdm(data_loader, desc="Getting predictions"):
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
    
    return np.array(all_labels), np.array(all_probs)


def compute_multiclass_threshold_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    thresholds: np.ndarray,
    class_names: List[str]
) -> Dict[str, List[Dict]]:
    """
    Compute threshold-dependent metrics for multi-class classification.
    
    For multi-class, we compute one-vs-rest metrics for each class.
    
    Args:
        y_true: Ground truth labels
        y_proba: Predicted probabilities
        thresholds: Array of thresholds
        class_names: List of class names
        
    Returns:
        Dictionary mapping class names to threshold sweep results
    """
    results = {}
    
    for class_idx, class_name in enumerate(class_names):
        class_results = compute_threshold_sweep(
            y_true, y_proba, thresholds, positive_class=class_idx
        )
        results[class_name] = class_results
    
    return results


def compute_confidence_threshold_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    thresholds: np.ndarray
) -> List[Dict]:
    """
    Compute metrics based on confidence threshold (reject low-confidence predictions).
    
    Args:
        y_true: Ground truth labels
        y_proba: Predicted probabilities
        thresholds: Confidence thresholds
        
    Returns:
        List of metric dictionaries for each threshold
    """
    y_pred = np.argmax(y_proba, axis=1)
    confidences = np.max(y_proba, axis=1)
    
    results = []
    
    for threshold in thresholds:
        # Predictions above threshold
        mask = confidences >= threshold
        
        if mask.sum() == 0:
            results.append({
                'threshold': float(threshold),
                'coverage': 0.0,
                'accuracy': 0.0,
                'n_samples': 0
            })
            continue
        
        # Compute metrics on accepted predictions
        accepted_preds = y_pred[mask]
        accepted_labels = y_true[mask]
        
        accuracy = (accepted_preds == accepted_labels).mean()
        coverage = mask.mean()
        
        results.append({
            'threshold': float(threshold),
            'coverage': float(coverage),
            'accuracy': float(accuracy),
            'n_samples': int(mask.sum()),
            'n_correct': int((accepted_preds == accepted_labels).sum())
        })
    
    return results


def find_optimal_threshold(
    threshold_data: List[Dict],
    criterion: str = 'f1'
) -> Tuple[float, Dict]:
    """
    Find optimal threshold based on criterion.
    
    Args:
        threshold_data: List of metric dictionaries
        criterion: Metric to optimize ('f1', 'accuracy', 'balanced')
        
    Returns:
        Tuple of (optimal_threshold, metrics_at_threshold)
    """
    if criterion == 'f1':
        values = [d['f1'] for d in threshold_data]
    elif criterion == 'accuracy':
        values = [d['accuracy'] for d in threshold_data]
    elif criterion == 'balanced':
        # Balance between precision and recall
        values = [2 * d['precision'] * d['recall'] / (d['precision'] + d['recall'] + 1e-10) 
                  for d in threshold_data]
    else:
        raise ValueError(f"Unknown criterion: {criterion}")
    
    best_idx = np.argmax(values)
    return threshold_data[best_idx]['threshold'], threshold_data[best_idx]


def run_threshold_analysis(config: Dict, args: argparse.Namespace):
    """
    Run comprehensive threshold analysis.
    
    Args:
        config: Configuration dictionary
        args: Command line arguments
    """
    device = get_device()
    
    # Setup paths
    output_config = config.get('output', {})
    eval_config = config.get('evaluation', {})
    
    run_dir = Path(args.run_dir if args.run_dir else output_config.get('run_dir', 'runs/baseline'))
    reports_dir = Path(output_config.get('reports_dir', 'reports'))
    figures_dir = Path(output_config.get('figures_dir', 'reports/figures'))
    
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("\nLoading data...")
    _, val_loader, _ = get_dataloaders(config)
    
    # Load model
    print("\nLoading model...")
    model = create_model(config)
    checkpoint_path = args.checkpoint if args.checkpoint else str(run_dir / 'best_model.pth')
    load_checkpoint(model, checkpoint_path, device)
    model = model.to(device)
    
    # Get predictions
    print("\nGetting predictions...")
    y_true, y_proba = get_predictions(model, val_loader, device)
    y_pred = np.argmax(y_proba, axis=1)
    confidences = np.max(y_proba, axis=1)
    
    class_names = list(RACE_CLASSES.values())
    
    # Define threshold range
    thresh_config = eval_config.get('threshold_sweep', {})
    thresholds = np.linspace(
        thresh_config.get('start', 0.0),
        thresh_config.get('end', 1.0),
        thresh_config.get('steps', 100)
    )
    
    print("\n" + "=" * 60)
    print("THRESHOLD ANALYSIS")
    print("=" * 60)
    
    # 1. Per-class threshold sweep (one-vs-rest)
    print("\n1. Computing per-class threshold metrics...")
    per_class_thresholds = compute_multiclass_threshold_metrics(
        y_true, y_proba, thresholds, class_names
    )
    
    # Save per-class threshold data
    for class_name, data in per_class_thresholds.items():
        df = pd.DataFrame(data)
        df.to_csv(reports_dir / f'threshold_sweep_{class_name.lower().replace(" ", "_")}.csv', 
                  index=False)
    
    # 2. Confidence threshold analysis
    print("\n2. Computing confidence threshold metrics...")
    confidence_metrics = compute_confidence_threshold_metrics(y_true, y_proba, thresholds)
    
    df_confidence = pd.DataFrame(confidence_metrics)
    df_confidence.to_csv(reports_dir / 'confidence_threshold_sweep.csv', index=False)
    
    # 3. Find optimal thresholds for each class
    print("\n3. Finding optimal thresholds...")
    optimal_thresholds = {}
    
    for class_name, data in per_class_thresholds.items():
        opt_thresh, opt_metrics = find_optimal_threshold(data, criterion='f1')
        optimal_thresholds[class_name] = {
            'threshold': opt_thresh,
            'f1': opt_metrics['f1'],
            'precision': opt_metrics['precision'],
            'recall': opt_metrics['recall']
        }
        print(f"  {class_name}: τ={opt_thresh:.3f}, F1={opt_metrics['f1']:.4f}")
    
    # Save optimal thresholds
    with open(reports_dir / 'optimal_thresholds.json', 'w') as f:
        json.dump(optimal_thresholds, f, indent=2)
    
    # 4. Generate combined threshold sweep CSV (for first class as example)
    print("\n4. Generating threshold sweep report...")
    first_class = class_names[0]
    df_sweep = pd.DataFrame(per_class_thresholds[first_class])
    df_sweep.to_csv(reports_dir / 'threshold_sweep.csv', index=False)
    
    # 5. Generate visualizations
    print("\n5. Generating visualizations...")
    
    # Metrics vs threshold for each class
    for class_name, data in per_class_thresholds.items():
        safe_name = class_name.lower().replace(" ", "_")
        plot_metrics_vs_threshold(
            data,
            metrics_to_plot=['precision', 'recall', 'f1', 'accuracy'],
            title=f"Metrics vs Threshold - {class_name}",
            save_path=str(figures_dir / f'metrics_vs_threshold_{safe_name}.png')
        )
    
    # Risk vs threshold (using first class)
    plot_risk_vs_threshold(
        per_class_thresholds[first_class],
        c_fp=1.0, c_fn=1.0,
        title=f"Risk vs Threshold - {first_class}",
        save_path=str(figures_dir / 'risk_vs_threshold.png')
    )
    
    # Combined metrics plot
    plot_metrics_vs_threshold(
        per_class_thresholds[first_class],
        title="Metrics vs Threshold (Example: White class)",
        save_path=str(figures_dir / 'metrics_vs_threshold.png')
    )
    
    # ROC and PR curves
    plot_roc_curve(
        y_true, y_proba, class_names,
        title="ROC Curves",
        save_path=str(figures_dir / 'roc_curve.png')
    )
    
    plot_precision_recall_curve(
        y_true, y_proba, class_names,
        title="Precision-Recall Curves",
        save_path=str(figures_dir / 'precision_recall_curve.png')
    )
    
    # 6. Confidence distribution analysis
    print("\n6. Analyzing confidence distribution...")
    
    confidence_stats = {
        'mean': float(confidences.mean()),
        'std': float(confidences.std()),
        'median': float(np.median(confidences)),
        'min': float(confidences.min()),
        'max': float(confidences.max()),
        'q25': float(np.percentile(confidences, 25)),
        'q75': float(np.percentile(confidences, 75))
    }
    
    # Per-class confidence stats
    per_class_confidence = {}
    for i, name in enumerate(class_names):
        mask = y_true == i
        class_conf = confidences[mask]
        per_class_confidence[name] = {
            'mean': float(class_conf.mean()),
            'std': float(class_conf.std()),
            'correct_mean': float(confidences[(mask) & (y_pred == y_true)].mean()) if ((mask) & (y_pred == y_true)).sum() > 0 else 0,
            'incorrect_mean': float(confidences[(mask) & (y_pred != y_true)].mean()) if ((mask) & (y_pred != y_true)).sum() > 0 else 0
        }
    
    confidence_analysis = {
        'overall': confidence_stats,
        'per_class': per_class_confidence
    }
    
    with open(reports_dir / 'confidence_analysis.json', 'w') as f:
        json.dump(confidence_analysis, f, indent=2)
    
    # 7. Summary report
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    print(f"\nOverall accuracy: {(y_pred == y_true).mean():.4f}")
    print(f"Mean confidence: {confidences.mean():.4f}")
    print(f"Confidence std: {confidences.std():.4f}")
    
    print(f"\nOptimal thresholds (by F1):")
    for name, data in optimal_thresholds.items():
        print(f"  {name}: τ={data['threshold']:.3f}")
    
    print(f"\nResults saved to: {reports_dir}")
    print(f"Figures saved to: {figures_dir}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Analyze thresholds for race classification')
    parser.add_argument('--config', type=str, default='configs/baseline.yaml',
                       help='Path to configuration file')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to model checkpoint')
    parser.add_argument('--run_dir', type=str, default=None,
                       help='Run directory containing checkpoint')
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Run analysis
    run_threshold_analysis(config, args)


if __name__ == '__main__':
    main()
