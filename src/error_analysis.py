"""
Error Analysis Script

This script implements comprehensive error analysis for the race classification model,
including error categorization, worst-slice analysis, and error case extraction
as required by Seminar 4.
"""

import os
import sys
import json
import argparse
import shutil
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from PIL import Image
from tqdm import tqdm
import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset import get_dataloaders, RACE_CLASSES, load_fairface_dataset
from src.models.classifier import RaceClassifier, create_model, load_checkpoint
from src.utils.metrics import compute_metrics, compute_per_class_metrics, compute_calibration_metrics
from src.utils.visualization import plot_confusion_matrix, plot_per_class_accuracy


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def get_device() -> torch.device:
    """Get available device."""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def get_predictions_with_metadata(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict]]:
    """
    Get predictions with full metadata.
    """
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    all_metadata = []

    with torch.no_grad():
        for images, labels, metadata in tqdm(data_loader, desc="Getting predictions"):
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

            batch_size = len(labels)
            for i in range(batch_size):
                sample_meta = {k: metadata[k][i] for k in metadata}
                all_metadata.append(sample_meta)
    
    return (
        np.array(all_preds),
        np.array(all_labels),
        np.array(all_probs),
        all_metadata
    )


def categorize_errors(
    predictions: np.ndarray,
    labels: np.ndarray,
    probabilities: np.ndarray,
    metadata: List[Dict],
    class_names: List[str]
) -> Dict[str, List[Dict]]:
    """
    Categorize predictions into different error types.
    """
    categories = {
        'correct': [],
        'incorrect': [],
        'high_confidence_errors': [],
        'low_confidence_errors': [],
        'boundary_cases': []
    }
    
    confidences = np.max(probabilities, axis=1)
    for i in range(len(predictions)):
        sample = {
            'index': metadata[i]['index'],
            'true_label': int(labels[i]),
            'true_class': class_names[labels[i]],
            'pred_label': int(predictions[i]),
            'pred_class': class_names[predictions[i]],
            'confidence': float(confidences[i]),
            'probabilities': probabilities[i].tolist(),
            'age': metadata[i]['age'],
            'gender': metadata[i]['gender']
        }
        
        is_correct = predictions[i] == labels[i]
        
        if is_correct:
            categories['correct'].append(sample)
        else:
            categories['incorrect'].append(sample)
            
            if confidences[i] > 0.7:
                categories['high_confidence_errors'].append(sample)
            elif confidences[i] < 0.4:
                categories['low_confidence_errors'].append(sample)
            
            sorted_probs = np.sort(probabilities[i])[::-1]
            if sorted_probs[0] - sorted_probs[1] < 0.2:
                categories['boundary_cases'].append(sample)
    
    return categories


def analyze_confusion_patterns(
    predictions: np.ndarray,
    labels: np.ndarray,
    class_names: List[str]
) -> Dict[str, Dict]:
    """
    Analyze common confusion patterns between classes.
    """
    n_classes = len(class_names)
    confusion = np.zeros((n_classes, n_classes), dtype=int)
    
    for pred, true in zip(predictions, labels):
        confusion[true, pred] += 1
    
    patterns = {}
    
    for i, true_class in enumerate(class_names):
        class_patterns = {
            'total': int(confusion[i].sum()),
            'correct': int(confusion[i, i]),
            'accuracy': float(confusion[i, i] / confusion[i].sum()) if confusion[i].sum() > 0 else 0,
            'confused_with': {}
        }
        
        for j, pred_class in enumerate(class_names):
            if i != j and confusion[i, j] > 0:
                class_patterns['confused_with'][pred_class] = {
                    'count': int(confusion[i, j]),
                    'rate': float(confusion[i, j] / confusion[i].sum())
                }
        
        class_patterns['confused_with'] = dict(
            sorted(class_patterns['confused_with'].items(), 
                   key=lambda x: x[1]['count'], reverse=True)
        )
        
        patterns[true_class] = class_patterns
    
    return patterns


def analyze_slices(
    predictions: np.ndarray,
    labels: np.ndarray,
    probabilities: np.ndarray,
    metadata: List[Dict],
    class_names: List[str]
) -> Dict[str, Dict]:
    """
    Analyze performance across different data slices.
    """
    slices = {}
    
    # Slice by race (per-class analysis)
    race_slices = {}
    for i, name in enumerate(class_names):
        mask = labels == i
        if mask.sum() > 0:
            slice_preds = predictions[mask]
            slice_labels = labels[mask]
            slice_probs = probabilities[mask]
            
            accuracy = (slice_preds == slice_labels).mean()
            avg_confidence = np.max(slice_probs, axis=1).mean()
            
            race_slices[name] = {
                'count': int(mask.sum()),
                'accuracy': float(accuracy),
                'avg_confidence': float(avg_confidence),
                'correct': int((slice_preds == slice_labels).sum()),
                'incorrect': int((slice_preds != slice_labels).sum())
            }
    
    slices['by_race'] = race_slices
    
    # Slice by gender
    gender_slices = {}
    genders = [m['gender'] for m in metadata]
    for gender_id in [0, 1]:
        gender_name = 'Male' if gender_id == 0 else 'Female'
        mask = np.array([g == gender_id for g in genders])
        if mask.sum() > 0:
            slice_preds = predictions[mask]
            slice_labels = labels[mask]
            
            accuracy = (slice_preds == slice_labels).mean()
            
            gender_slices[gender_name] = {
                'count': int(mask.sum()),
                'accuracy': float(accuracy)
            }
    
    slices['by_gender'] = gender_slices
    
    # Slice by age group
    age_slices = {}
    ages = [m['age'] for m in metadata]
    age_groups = {
        'young': [0, 1, 2],
        'adult': [3, 4, 5],
        'senior': [6, 7, 8]
    }
    
    for group_name, age_ids in age_groups.items():
        mask = np.array([a in age_ids for a in ages])
        if mask.sum() > 0:
            slice_preds = predictions[mask]
            slice_labels = labels[mask]
            
            accuracy = (slice_preds == slice_labels).mean()
            
            age_slices[group_name] = {
                'count': int(mask.sum()),
                'accuracy': float(accuracy)
            }
    
    slices['by_age'] = age_slices
    
    # Slice by confidence level
    confidence_slices = {}
    confidences = np.max(probabilities, axis=1)
    confidence_bins = [
        ('very_low', 0.0, 0.3),
        ('low', 0.3, 0.5),
        ('medium', 0.5, 0.7),
        ('high', 0.7, 0.9),
        ('very_high', 0.9, 1.0)
    ]
    
    for bin_name, low, high in confidence_bins:
        mask = (confidences >= low) & (confidences < high)
        if mask.sum() > 0:
            slice_preds = predictions[mask]
            slice_labels = labels[mask]
            
            accuracy = (slice_preds == slice_labels).mean()
            
            confidence_slices[bin_name] = {
                'count': int(mask.sum()),
                'accuracy': float(accuracy),
                'confidence_range': f'{low:.1f}-{high:.1f}'
            }
    
    slices['by_confidence'] = confidence_slices
    
    return slices


def find_worst_slices(slices: Dict[str, Dict]) -> List[Dict]:
    """
    Find the worst performing slices.
    """
    worst = []
    
    for slice_type, slice_data in slices.items():
        for slice_name, metrics in slice_data.items():
            if 'accuracy' in metrics:
                worst.append({
                    'slice_type': slice_type,
                    'slice_name': slice_name,
                    'accuracy': metrics['accuracy'],
                    'count': metrics['count']
                })
    
    worst.sort(key=lambda x: x['accuracy'])
    return worst[:10]


def run_error_analysis(config: Dict, args: argparse.Namespace):
    """
    Run comprehensive error analysis.
    """
    device = get_device()
    
    # Setup paths
    output_config = config.get('output', {})
    
    run_dir = Path(args.run_dir if args.run_dir else output_config.get('run_dir', 'runs/baseline'))
    reports_dir = Path(output_config.get('reports_dir', 'reports'))
    figures_dir = Path(output_config.get('figures_dir', 'reports/figures'))
    error_cases_dir = reports_dir / 'error_cases'
    
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    # Create error case directories
    for subdir in ['false_positive', 'false_negative', 'true_positive', 'true_negative']:
        (error_cases_dir / subdir).mkdir(parents=True, exist_ok=True)
    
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
    predictions, labels, probabilities, metadata = get_predictions_with_metadata(
        model, val_loader, device
    )
    
    class_names = list(RACE_CLASSES.values())
    
    print("\n" + "=" * 60)
    print("ERROR ANALYSIS")
    print("=" * 60)
    
    # 1. Overall metrics
    print("\n1. Computing overall metrics...")
    overall_metrics = compute_metrics(labels, predictions, probabilities, class_names)
    
    print(f"   Accuracy: {overall_metrics['accuracy']:.4f}")
    print(f"   F1 Macro: {overall_metrics['f1_macro']:.4f}")
    print(f"   Accuracy Gap: {overall_metrics['accuracy_gap']:.4f}")
    
    # 2. Categorize errors
    print("\n2. Categorizing errors...")
    error_categories = categorize_errors(
        predictions, labels, probabilities, metadata, class_names
    )
    
    print(f"   Correct: {len(error_categories['correct'])}")
    print(f"   Incorrect: {len(error_categories['incorrect'])}")
    print(f"   High confidence errors: {len(error_categories['high_confidence_errors'])}")
    print(f"   Low confidence errors: {len(error_categories['low_confidence_errors'])}")
    print(f"   Boundary cases: {len(error_categories['boundary_cases'])}")
    
    # 3. Analyze confusion patterns
    print("\n3. Analyzing confusion patterns...")
    confusion_patterns = analyze_confusion_patterns(predictions, labels, class_names)
    
    print("\n   Most common confusions:")
    for true_class, patterns in confusion_patterns.items():
        if patterns['confused_with']:
            top_confusion = list(patterns['confused_with'].items())[0]
            print(f"   {true_class} -> {top_confusion[0]}: {top_confusion[1]['count']} ({top_confusion[1]['rate']:.2%})")
    
    # 4. Slice analysis
    print("\n4. Analyzing slices...")
    slice_analysis = analyze_slices(
        predictions, labels, probabilities, metadata, class_names
    )
    
    # 5. Find worst slices
    print("\n5. Finding worst slices...")
    worst_slices = find_worst_slices(slice_analysis)
    
    print("\n   Worst performing slices:")
    for ws in worst_slices[:5]:
        print(f"   {ws['slice_type']}/{ws['slice_name']}: {ws['accuracy']:.4f} (n={ws['count']})")
    
    # 6. Calibration analysis
    print("\n6. Analyzing calibration...")
    calibration = compute_calibration_metrics(labels, probabilities)
    
    print(f"   ECE: {calibration['ece']:.4f}")
    print(f"   MCE: {calibration['mce']:.4f}")
    print(f"   Avg Confidence: {calibration['avg_confidence']:.4f}")
    
    # Save results
    print("\n7. Saving results...")
    
    # Save error categories summary
    error_summary = {
        'total_samples': len(predictions),
        'correct': len(error_categories['correct']),
        'incorrect': len(error_categories['incorrect']),
        'high_confidence_errors': len(error_categories['high_confidence_errors']),
        'low_confidence_errors': len(error_categories['low_confidence_errors']),
        'boundary_cases': len(error_categories['boundary_cases']),
        'error_rate': len(error_categories['incorrect']) / len(predictions)
    }
    
    with open(reports_dir / 'error_summary.json', 'w') as f:
        json.dump(error_summary, f, indent=2)
    
    # Save confusion patterns
    with open(reports_dir / 'confusion_patterns.json', 'w') as f:
        json.dump(confusion_patterns, f, indent=2)
    
    # Save slice analysis
    with open(reports_dir / 'slice_metrics.json', 'w') as f:
        json.dump(slice_analysis, f, indent=2)
    
    # Save slice metrics as CSV
    slice_rows = []
    for slice_type, slice_data in slice_analysis.items():
        for slice_name, metrics in slice_data.items():
            row = {
                'slice_type': slice_type,
                'slice_name': slice_name,
                **metrics
            }
            slice_rows.append(row)
    
    df_slices = pd.DataFrame(slice_rows)
    df_slices.to_csv(reports_dir / 'slice_metrics.csv', index=False)
    
    # Save worst slices
    with open(reports_dir / 'worst_slices.json', 'w') as f:
        json.dump(worst_slices, f, indent=2)
    
    # Save sample error cases (indices only, for reference)
    error_case_samples = {
        'high_confidence_errors': [int(e['index']) for e in error_categories['high_confidence_errors'][:50]],
        'low_confidence_errors': [int(e['index']) for e in error_categories['low_confidence_errors'][:50]],
        'boundary_cases': [int(e['index']) for e in error_categories['boundary_cases'][:50]]
    }
    
    with open(reports_dir / 'error_case_indices.json', 'w') as f:
        json.dump(error_case_samples, f, indent=2)
    
    # Generate visualizations
    print("\n8. Generating visualizations...")
    
    # Confusion matrix
    from sklearn.metrics import confusion_matrix as sk_confusion_matrix
    cm = sk_confusion_matrix(labels, predictions)
    plot_confusion_matrix(
        cm, class_names, normalize=True,
        title="Confusion Matrix",
        save_path=str(figures_dir / 'confusion_matrix_errors.png')
    )
    
    # Per-class accuracy
    plot_per_class_accuracy(
        overall_metrics['accuracy_per_class'], class_names,
        title="Per-Class Accuracy",
        save_path=str(figures_dir / 'per_class_accuracy.png')
    )
    
    # Generate error analysis report
    generate_error_report(
        reports_dir,
        overall_metrics,
        error_summary,
        confusion_patterns,
        slice_analysis,
        worst_slices,
        calibration,
        class_names
    )
    
    print(f"\nResults saved to: {reports_dir}")
    print(f"Figures saved to: {figures_dir}")


def generate_error_report(
    reports_dir: Path,
    metrics: Dict,
    error_summary: Dict,
    confusion_patterns: Dict,
    slice_analysis: Dict,
    worst_slices: List[Dict],
    calibration: Dict,
    class_names: List[str]
):
    """
    Generate markdown error analysis report.
    """
    report = []
    report.append("# Error Analysis Report\n")
    
    report.append("## 1. Overall Performance\n")
    report.append(f"- **Accuracy**: {metrics['accuracy']:.4f}")
    report.append(f"- **F1 Score (macro)**: {metrics['f1_macro']:.4f}")
    report.append(f"- **Precision (macro)**: {metrics['precision_macro']:.4f}")
    report.append(f"- **Recall (macro)**: {metrics['recall_macro']:.4f}")
    report.append(f"- **Accuracy Gap**: {metrics['accuracy_gap']:.4f}\n")
    
    report.append("## 2. Error Summary\n")
    report.append(f"- Total samples: {error_summary['total_samples']}")
    report.append(f"- Correct predictions: {error_summary['correct']}")
    report.append(f"- Incorrect predictions: {error_summary['incorrect']}")
    report.append(f"- Error rate: {error_summary['error_rate']:.2%}")
    report.append(f"- High confidence errors: {error_summary['high_confidence_errors']}")
    report.append(f"- Low confidence errors: {error_summary['low_confidence_errors']}")
    report.append(f"- Boundary cases: {error_summary['boundary_cases']}\n")
    
    report.append("## 3. Confusion Patterns\n")
    report.append("Most common misclassifications:\n")
    for true_class, patterns in confusion_patterns.items():
        if patterns['confused_with']:
            report.append(f"\n### {true_class}")
            report.append(f"- Accuracy: {patterns['accuracy']:.2%}")
            report.append("- Confused with:")
            for pred_class, conf_data in list(patterns['confused_with'].items())[:3]:
                report.append(f"  - {pred_class}: {conf_data['count']} ({conf_data['rate']:.2%})")
    
    report.append("\n## 4. Worst Slices\n")
    report.append("| Slice Type | Slice Name | Accuracy | Count |")
    report.append("|------------|------------|----------|-------|")
    for ws in worst_slices[:10]:
        report.append(f"| {ws['slice_type']} | {ws['slice_name']} | {ws['accuracy']:.4f} | {ws['count']} |")
    
    report.append("\n## 5. Calibration Analysis\n")
    report.append(f"- **ECE (Expected Calibration Error)**: {calibration['ece']:.4f}")
    report.append(f"- **MCE (Maximum Calibration Error)**: {calibration['mce']:.4f}")
    report.append(f"- **Average Confidence**: {calibration['avg_confidence']:.4f}")
    report.append(f"- **Average Accuracy**: {calibration['avg_accuracy']:.4f}")
    
    if calibration['avg_confidence'] > calibration['avg_accuracy']:
        report.append("\n**Note**: Model is overconfident (confidence > accuracy)")
    else:
        report.append("\n**Note**: Model is underconfident (confidence < accuracy)")
    
    report.append("\n## 6. Per-Class Performance\n")
    report.append("| Class | Accuracy | Precision | Recall | F1 |")
    report.append("|-------|----------|-----------|--------|-----|")
    for i, name in enumerate(class_names):
        acc = metrics['accuracy_per_class'][i]
        prec = metrics['precision_per_class'][i]
        rec = metrics['recall_per_class'][i]
        f1 = metrics['f1_per_class'][i]
        report.append(f"| {name} | {acc:.4f} | {prec:.4f} | {rec:.4f} | {f1:.4f} |")
    
    report.append("\n## 7. Key Findings\n")
    
    # Identify key issues
    min_acc_class = class_names[np.argmin(metrics['accuracy_per_class'])]
    max_acc_class = class_names[np.argmax(metrics['accuracy_per_class'])]
    
    report.append(f"1. **Best performing class**: {max_acc_class} ({max(metrics['accuracy_per_class']):.2%})")
    report.append(f"2. **Worst performing class**: {min_acc_class} ({min(metrics['accuracy_per_class']):.2%})")
    report.append(f"3. **Accuracy gap**: {metrics['accuracy_gap']:.2%} between best and worst classes")
    
    if error_summary['high_confidence_errors'] > 0:
        hce_rate = error_summary['high_confidence_errors'] / error_summary['incorrect']
        report.append(f"4. **High confidence errors**: {hce_rate:.1%} of errors are high confidence (>0.7)")
    
    # Write report
    with open(reports_dir / 'error_analysis.md', 'w') as f:
        f.write('\n'.join(report))


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Run error analysis on race classification model')
    parser.add_argument('--config', type=str, default='configs/baseline.yaml',
                       help='Path to configuration file')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to model checkpoint')
    parser.add_argument('--run_dir', type=str, default=None,
                       help='Run directory containing checkpoint')
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Run error analysis
    run_error_analysis(config, args)


if __name__ == '__main__':
    main()
