"""
Metrics Computation Utilities

This module provides functions for computing classification metrics,
calibration metrics, and per-class performance analysis.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None
) -> Dict:
    """
    Compute comprehensive classification metrics.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        y_proba: Predicted probabilities (optional)
        class_names: List of class names (optional)
        
    Returns:
        Dictionary containing all computed metrics
    """
    metrics = {}
    
    # Basic metrics
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    metrics['precision_macro'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['recall_macro'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['f1_macro'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
    
    metrics['precision_weighted'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    metrics['recall_weighted'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    metrics['f1_weighted'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    # Per-class metrics
    num_classes = len(np.unique(y_true))
    precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
    recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
    
    metrics['precision_per_class'] = precision_per_class.tolist()
    metrics['recall_per_class'] = recall_per_class.tolist()
    metrics['f1_per_class'] = f1_per_class.tolist()
    
    # Confusion matrix
    metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred).tolist()
    
    # Per-class accuracy
    cm = confusion_matrix(y_true, y_pred)
    per_class_accuracy = cm.diagonal() / cm.sum(axis=1)
    metrics['accuracy_per_class'] = per_class_accuracy.tolist()
    
    # Worst-slice metrics
    metrics['accuracy_min'] = float(np.min(per_class_accuracy))
    metrics['accuracy_max'] = float(np.max(per_class_accuracy))
    metrics['accuracy_gap'] = float(np.max(per_class_accuracy) - np.min(per_class_accuracy))
    
    # AUC metrics (if probabilities provided)
    if y_proba is not None:
        try:
            metrics['auc_macro'] = roc_auc_score(
                y_true, y_proba, multi_class='ovr', average='macro'
            )
            metrics['auc_weighted'] = roc_auc_score(
                y_true, y_proba, multi_class='ovr', average='weighted'
            )
        except ValueError:
            metrics['auc_macro'] = None
            metrics['auc_weighted'] = None
    
    # Classification report
    if class_names:
        metrics['classification_report'] = classification_report(
            y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
        )
    
    return metrics


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    normalize: Optional[str] = None
) -> np.ndarray:
    """
    Compute confusion matrix with optional normalization.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        normalize: Normalization mode ('true', 'pred', 'all', or None)
        
    Returns:
        Confusion matrix array
    """
    cm = confusion_matrix(y_true, y_pred)
    
    if normalize == 'true':
        cm = cm.astype('float') / cm.sum(axis=1, keepdims=True)
    elif normalize == 'pred':
        cm = cm.astype('float') / cm.sum(axis=0, keepdims=True)
    elif normalize == 'all':
        cm = cm.astype('float') / cm.sum()
    
    return cm


def compute_per_class_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None
) -> Dict[str, Dict]:
    """
    Compute detailed metrics for each class.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        y_proba: Predicted probabilities (optional)
        class_names: List of class names (optional)
        
    Returns:
        Dictionary mapping class names to their metrics
    """
    num_classes = len(np.unique(y_true))
    if class_names is None:
        class_names = [f"Class_{i}" for i in range(num_classes)]
    
    cm = confusion_matrix(y_true, y_pred)
    
    per_class = {}
    for i, name in enumerate(class_names):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - tp - fp - fn
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        per_class[name] = {
            'tp': int(tp),
            'fp': int(fp),
            'fn': int(fn),
            'tn': int(tn),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
            'support': int(cm[i, :].sum())
        }
        
        # Add AUC if probabilities available
        if y_proba is not None:
            y_true_binary = (y_true == i).astype(int)
            try:
                per_class[name]['auc'] = float(roc_auc_score(y_true_binary, y_proba[:, i]))
            except ValueError:
                per_class[name]['auc'] = None
    
    return per_class


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 15
) -> Dict:
    """
    Compute calibration metrics including ECE.
    
    Args:
        y_true: Ground truth labels
        y_proba: Predicted probabilities
        n_bins: Number of bins for calibration
        
    Returns:
        Dictionary containing calibration metrics
    """
    # Get predicted class and confidence
    y_pred = np.argmax(y_proba, axis=1)
    confidences = np.max(y_proba, axis=1)
    accuracies = (y_pred == y_true).astype(float)
    
    # Compute ECE
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    bin_data = []
    
    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        
        # Find samples in this bin
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            avg_confidence = confidences[in_bin].mean()
            avg_accuracy = accuracies[in_bin].mean()
            ece += np.abs(avg_accuracy - avg_confidence) * prop_in_bin
            
            bin_data.append({
                'bin_lower': float(bin_lower),
                'bin_upper': float(bin_upper),
                'avg_confidence': float(avg_confidence),
                'avg_accuracy': float(avg_accuracy),
                'count': int(in_bin.sum()),
                'proportion': float(prop_in_bin)
            })
        else:
            bin_data.append({
                'bin_lower': float(bin_lower),
                'bin_upper': float(bin_upper),
                'avg_confidence': None,
                'avg_accuracy': None,
                'count': 0,
                'proportion': 0.0
            })
    
    # Maximum Calibration Error
    mce = 0.0
    for bd in bin_data:
        if bd['avg_confidence'] is not None:
            mce = max(mce, abs(bd['avg_accuracy'] - bd['avg_confidence']))
    
    # Average confidence and accuracy
    avg_confidence = float(confidences.mean())
    avg_accuracy = float(accuracies.mean())
    
    # Overconfidence ratio
    overconfident = (confidences > accuracies.mean()).mean()
    
    return {
        'ece': float(ece),
        'mce': float(mce),
        'avg_confidence': avg_confidence,
        'avg_accuracy': avg_accuracy,
        'overconfidence_ratio': float(overconfident),
        'n_bins': n_bins,
        'bin_data': bin_data
    }


def compute_threshold_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
    positive_class: int = 1
) -> Dict:
    """
    Compute binary classification metrics at a specific threshold.
    
    For multi-class, this treats one class as positive vs rest.
    
    Args:
        y_true: Ground truth labels
        y_proba: Predicted probabilities
        threshold: Decision threshold
        positive_class: Which class to treat as positive
        
    Returns:
        Dictionary of metrics at this threshold
    """
    # Binary conversion
    y_true_binary = (y_true == positive_class).astype(int)
    y_score = y_proba[:, positive_class]
    y_pred_binary = (y_score >= threshold).astype(int)
    
    # Compute confusion matrix elements
    tp = ((y_pred_binary == 1) & (y_true_binary == 1)).sum()
    fp = ((y_pred_binary == 1) & (y_true_binary == 0)).sum()
    tn = ((y_pred_binary == 0) & (y_true_binary == 0)).sum()
    fn = ((y_pred_binary == 0) & (y_true_binary == 1)).sum()
    
    # Compute metrics
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    tpr = recall
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (tp + tn) / (tp + fp + tn + fn)
    
    return {
        'threshold': float(threshold),
        'tp': int(tp),
        'fp': int(fp),
        'tn': int(tn),
        'fn': int(fn),
        'precision': float(precision),
        'recall': float(recall),
        'fpr': float(fpr),
        'tpr': float(tpr),
        'f1': float(f1),
        'accuracy': float(accuracy)
    }


def compute_threshold_sweep(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    thresholds: np.ndarray,
    positive_class: int = 1
) -> List[Dict]:
    """
    Compute metrics across a range of thresholds.
    
    Args:
        y_true: Ground truth labels
        y_proba: Predicted probabilities
        thresholds: Array of thresholds to evaluate
        positive_class: Which class to treat as positive
        
    Returns:
        List of metric dictionaries for each threshold
    """
    results = []
    for threshold in thresholds:
        metrics = compute_threshold_metrics(
            y_true, y_proba, threshold, positive_class
        )
        results.append(metrics)
    return results


if __name__ == "__main__":
    # Test metrics computation
    np.random.seed(42)
    
    # Generate dummy data
    n_samples = 1000
    n_classes = 7
    
    y_true = np.random.randint(0, n_classes, n_samples)
    y_proba = np.random.dirichlet(np.ones(n_classes), n_samples)
    y_pred = np.argmax(y_proba, axis=1)
    
    # Test compute_metrics
    print("Testing compute_metrics...")
    metrics = compute_metrics(y_true, y_pred, y_proba)
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"F1 Macro: {metrics['f1_macro']:.4f}")
    print(f"Accuracy Gap: {metrics['accuracy_gap']:.4f}")
    
    # Test calibration metrics
    print("\nTesting compute_calibration_metrics...")
    cal_metrics = compute_calibration_metrics(y_true, y_proba)
    print(f"ECE: {cal_metrics['ece']:.4f}")
    print(f"MCE: {cal_metrics['mce']:.4f}")
    print(f"Avg Confidence: {cal_metrics['avg_confidence']:.4f}")
