"""
Evaluation Script for Race Classification Model

This script implements comprehensive evaluation of trained models,
including metrics computation, confusion matrix analysis, and per-class performance.
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset import get_dataloaders, RACE_CLASSES
from src.models.classifier import RaceClassifier, create_model, load_checkpoint
from src.utils.metrics import (
    compute_metrics,
    compute_confusion_matrix,
    compute_per_class_metrics,
    compute_calibration_metrics
)
from src.utils.visualization import (
    plot_confusion_matrix,
    plot_roc_curve,
    plot_precision_recall_curve,
    plot_reliability_diagram,
    plot_per_class_accuracy
)


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def get_device() -> torch.device:
    """Get available device (GPU or CPU)."""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    return device


def evaluate_model(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    desc: str = "Evaluating"
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict]]:
    """
    Evaluate model on a dataset.
    
    Args:
        model: Model to evaluate
        data_loader: Data loader
        device: Device to use
        desc: Progress bar description
        
    Returns:
        Tuple of (predictions, labels, probabilities, metadata_list)
    """
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    all_metadata = []
    
    with torch.no_grad():
        for images, labels, metadata in tqdm(data_loader, desc=desc):
            images = images.to(device)
            
            # Forward pass
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
            all_metadata.extend(metadata)
    
    return (
        np.array(all_preds),
        np.array(all_labels),
        np.array(all_probs),
        all_metadata
    )


def run_evaluation(config: Dict, args: argparse.Namespace):
    """
    Run full evaluation pipeline.
    
    Args:
        config: Configuration dictionary
        args: Command line arguments
    """
    device = get_device()
    
    # Setup paths
    output_config = config.get('output', {})
    run_dir = Path(args.run_dir if args.run_dir else output_config.get('run_dir', 'runs/baseline'))
    reports_dir = Path(output_config.get('reports_dir', 'reports'))
    figures_dir = Path(output_config.get('figures_dir', 'reports/figures'))
    
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("\nLoading data...")
    _, val_loader, test_loader = get_dataloaders(config)
    
    # Create and load model
    print("\nLoading model...")
    model = create_model(config)
    
    checkpoint_path = args.checkpoint if args.checkpoint else str(run_dir / 'best_model.pth')
    checkpoint = load_checkpoint(model, checkpoint_path, device)
    model = model.to(device)
    
    print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    
    # Get class names
    class_names = list(RACE_CLASSES.values())
    
    # Evaluate on validation set
    print("\nEvaluating on validation set...")
    val_preds, val_labels, val_probs, val_metadata = evaluate_model(
        model, val_loader, device, "Validation"
    )
    
    # Compute comprehensive metrics
    print("\nComputing metrics...")
    
    # Overall metrics
    metrics = compute_metrics(val_labels, val_preds, val_probs, class_names)
    
    # Per-class metrics
    per_class = compute_per_class_metrics(val_labels, val_preds, val_probs, class_names)
    
    # Calibration metrics
    calibration = compute_calibration_metrics(val_labels, val_probs)
    
    # Confusion matrix
    cm = compute_confusion_matrix(val_labels, val_preds)
    cm_normalized = compute_confusion_matrix(val_labels, val_preds, normalize='true')
    
    # Print results
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    
    print(f"\nOverall Metrics:")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  F1 (macro): {metrics['f1_macro']:.4f}")
    print(f"  Precision (macro): {metrics['precision_macro']:.4f}")
    print(f"  Recall (macro): {metrics['recall_macro']:.4f}")
    
    if metrics.get('auc_macro'):
        print(f"  AUC (macro): {metrics['auc_macro']:.4f}")
    
    print(f"\nFairness Metrics:")
    print(f"  Min class accuracy: {metrics['accuracy_min']:.4f}")
    print(f"  Max class accuracy: {metrics['accuracy_max']:.4f}")
    print(f"  Accuracy gap: {metrics['accuracy_gap']:.4f}")
    
    print(f"\nCalibration Metrics:")
    print(f"  ECE: {calibration['ece']:.4f}")
    print(f"  MCE: {calibration['mce']:.4f}")
    print(f"  Avg confidence: {calibration['avg_confidence']:.4f}")
    
    print(f"\nPer-Class Accuracy:")
    for name, acc in zip(class_names, metrics['accuracy_per_class']):
        print(f"  {name}: {acc:.4f}")
    
    # Save metrics
    print("\nSaving results...")
    
    # Save overall metrics
    with open(reports_dir / 'evaluation_metrics.json', 'w') as f:
        # Convert numpy types to Python types for JSON serialization
        metrics_json = {}
        for k, v in metrics.items():
            if isinstance(v, np.ndarray):
                metrics_json[k] = v.tolist()
            elif isinstance(v, (np.floating, np.integer)):
                metrics_json[k] = float(v)
            else:
                metrics_json[k] = v
        json.dump(metrics_json, f, indent=2)
    
    # Save per-class metrics
    with open(reports_dir / 'per_class_metrics.json', 'w') as f:
        json.dump(per_class, f, indent=2)
    
    # Save calibration metrics
    with open(reports_dir / 'calibration.json', 'w') as f:
        json.dump(calibration, f, indent=2)
    
    # Save confusion matrix
    np.save(reports_dir / 'confusion_matrix.npy', cm)
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    
    # Confusion matrix plot
    plot_confusion_matrix(
        cm, class_names, normalize=True,
        title="Confusion Matrix (Normalized)",
        save_path=str(figures_dir / 'confusion_matrix.png')
    )
    
    # ROC curves
    plot_roc_curve(
        val_labels, val_probs, class_names,
        title="ROC Curves by Race",
        save_path=str(figures_dir / 'roc_curve.png')
    )
    
    # Precision-Recall curves
    plot_precision_recall_curve(
        val_labels, val_probs, class_names,
        title="Precision-Recall Curves by Race",
        save_path=str(figures_dir / 'precision_recall_curve.png')
    )
    
    # Reliability diagram
    plot_reliability_diagram(
        calibration,
        title="Reliability Diagram",
        save_path=str(figures_dir / 'reliability_diagram.png')
    )
    
    # Per-class accuracy bar chart
    plot_per_class_accuracy(
        metrics['accuracy_per_class'], class_names,
        title="Per-Class Accuracy",
        save_path=str(figures_dir / 'per_class_accuracy.png')
    )
    
    # Save predictions for further analysis
    np.savez(
        reports_dir / 'predictions.npz',
        predictions=val_preds,
        labels=val_labels,
        probabilities=val_probs
    )
    
    print(f"\nResults saved to: {reports_dir}")
    print(f"Figures saved to: {figures_dir}")
    
    return metrics, per_class, calibration


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Evaluate race classification model')
    parser.add_argument('--config', type=str, default='configs/baseline.yaml',
                       help='Path to configuration file')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to model checkpoint')
    parser.add_argument('--run_dir', type=str, default=None,
                       help='Run directory containing checkpoint')
    parser.add_argument('--split', type=str, default='val',
                       choices=['val', 'test'],
                       help='Which split to evaluate on')
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Run evaluation
    run_evaluation(config, args)


if __name__ == '__main__':
    main()
