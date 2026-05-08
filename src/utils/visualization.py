"""
Visualization Utilities

This module provides functions for creating plots and visualizations
for model evaluation and analysis.
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.figure
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve, auc


def set_plot_style():
    """Set consistent plot style."""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['figure.figsize'] = (10, 8)
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.labelsize'] = 14
    plt.rcParams['axes.titlesize'] = 16
    plt.rcParams['legend.fontsize'] = 12


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    normalize: bool = True,
    title: str = "Confusion Matrix",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 10)
) -> Any:
    """
    Plot confusion matrix heatmap.
    
    Args:
        cm: Confusion matrix array
        class_names: List of class names
        normalize: Whether to normalize the matrix
        title: Plot title
        save_path: Path to save figure (optional)
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    set_plot_style()
    
    if normalize:
        cm_normalized = cm.astype('float') / cm.sum(axis=1, keepdims=True)
        cm_display = cm_normalized
        fmt = '.2f'
    else:
        cm_display = cm
        fmt = 'd'
    
    fig, ax = plt.subplots(figsize=figsize)
    
    sns.heatmap(
        cm_display,
        annot=True,
        fmt=fmt,
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        cbar_kws={'label': 'Proportion' if normalize else 'Count'}
    )
    
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title(title)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_roc_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    class_names: List[str],
    title: str = "ROC Curves",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8)
) -> Any:
    """
    Plot ROC curves for multi-class classification.
    
    Args:
        y_true: Ground truth labels
        y_proba: Predicted probabilities
        class_names: List of class names
        title: Plot title
        save_path: Path to save figure (optional)
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    set_plot_style()
    
    fig, ax = plt.subplots(figsize=figsize)
    
    n_classes = len(class_names)
    colors = plt.cm.get_cmap('tab10')(np.linspace(0, 1, n_classes))
    
    for i, (name, color) in enumerate(zip(class_names, colors)):
        y_true_binary = (y_true == i).astype(int)
        fpr, tpr, _ = roc_curve(y_true_binary, y_proba[:, i])
        roc_auc = auc(fpr, tpr)
        
        ax.plot(
            fpr, tpr,
            color=color,
            lw=2,
            label=f'{name} (AUC = {roc_auc:.3f})'
        )
    
    ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Random')
    
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(title)
    ax.legend(loc='lower right')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    class_names: List[str],
    title: str = "Precision-Recall Curves",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8)
) -> Any:
    """
    Plot precision-recall curves for multi-class classification.
    
    Args:
        y_true: Ground truth labels
        y_proba: Predicted probabilities
        class_names: List of class names
        title: Plot title
        save_path: Path to save figure (optional)
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    set_plot_style()
    
    fig, ax = plt.subplots(figsize=figsize)
    
    n_classes = len(class_names)
    colors = plt.cm.get_cmap('tab10')(np.linspace(0, 1, n_classes))
    
    for i, (name, color) in enumerate(zip(class_names, colors)):
        y_true_binary = (y_true == i).astype(int)
        precision, recall, _ = precision_recall_curve(y_true_binary, y_proba[:, i])
        pr_auc = auc(recall, precision)
        
        ax.plot(
            recall, precision,
            color=color,
            lw=2,
            label=f'{name} (AP = {pr_auc:.3f})'
        )
    
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title(title)
    ax.legend(loc='lower left')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_reliability_diagram(
    calibration_data: Dict,
    title: str = "Reliability Diagram",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8)
) -> Any:
    """
    Plot reliability diagram for calibration analysis.
    
    Args:
        calibration_data: Dictionary from compute_calibration_metrics
        title: Plot title
        save_path: Path to save figure (optional)
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    set_plot_style()
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, 
                                    gridspec_kw={'height_ratios': [3, 1]})
    
    bin_data = calibration_data['bin_data']
    
    confidences = []
    accuracies = []
    counts_all = []   # <-- will have length = number of bins

    for bd in bin_data:
        counts_all.append(bd['count'])   # Append count for every bin
        if bd['avg_confidence'] is not None:   # Only non-empty bins for these arrays
            confidences.append(bd['avg_confidence'])
            accuracies.append(bd['avg_accuracy'])

    confidences = np.array(confidences)
    accuracies = np.array(accuracies)
    counts_all = np.array(counts_all)
    
    # Plot reliability diagram
    ax1.bar(confidences, accuracies, width=0.08, alpha=0.7, 
            edgecolor='black', label='Outputs')
    ax1.plot([0, 1], [0, 1], 'k--', lw=2, label='Perfect calibration')
    
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.set_xlabel('Mean Predicted Confidence')
    ax1.set_ylabel('Fraction of Positives')
    ax1.set_title(f"{title}\nECE = {calibration_data['ece']:.4f}")
    ax1.legend(loc='upper left')
    
    # Plot histogram of predictions
    bin_edges = np.linspace(0, 1, len(bin_data) + 1)
    ax2.bar(bin_edges[:-1], counts_all, width=1/len(bin_data), 
            align='edge', alpha=0.7, edgecolor='black')
    ax2.set_xlim(0, 1)
    ax2.set_xlabel('Confidence')
    ax2.set_ylabel('Count')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_metrics_vs_threshold(
    threshold_data: List[Dict],
    metrics_to_plot: List[str] = ['precision', 'recall', 'f1', 'accuracy'],
    title: str = "Metrics vs Threshold",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 8)
) -> Any:
    """
    Plot metrics as a function of decision threshold.
    
    Args:
        threshold_data: List of metric dictionaries from threshold sweep
        metrics_to_plot: Which metrics to include
        title: Plot title
        save_path: Path to save figure (optional)
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    set_plot_style()
    
    fig, ax = plt.subplots(figsize=figsize)
    
    thresholds = [d['threshold'] for d in threshold_data]
    
    colors = plt.cm.get_cmap('tab10')(np.linspace(0, 1, len(metrics_to_plot)))
    
    for metric, color in zip(metrics_to_plot, colors):
        values = [d[metric] for d in threshold_data]
        ax.plot(thresholds, values, lw=2, label=metric.capitalize(), color=color)
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel('Threshold')
    ax.set_ylabel('Metric Value')
    ax.set_title(title)
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_risk_vs_threshold(
    threshold_data: List[Dict],
    c_fp: float = 1.0,
    c_fn: float = 1.0,
    title: str = "Risk vs Threshold",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8)
) -> Any:
    """
    Plot risk function as a function of threshold.
    
    Args:
        threshold_data: List of metric dictionaries from threshold sweep
        c_fp: Cost of false positive
        c_fn: Cost of false negative
        title: Plot title
        save_path: Path to save figure (optional)
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    set_plot_style()
    
    fig, ax = plt.subplots(figsize=figsize)
    
    thresholds = [d['threshold'] for d in threshold_data]
    risks = [c_fp * d['fp'] + c_fn * d['fn'] for d in threshold_data]
    
    # Normalize risk
    total_samples = threshold_data[0]['tp'] + threshold_data[0]['fp'] + \
                   threshold_data[0]['tn'] + threshold_data[0]['fn']
    risks_normalized = [r / total_samples for r in risks]
    
    ax.plot(thresholds, risks_normalized, lw=2, color='red')
    
    # Find optimal threshold
    min_idx = np.argmin(risks_normalized)
    optimal_threshold = thresholds[min_idx]
    min_risk = risks_normalized[min_idx]
    
    ax.axvline(x=optimal_threshold, color='green', linestyle='--', 
               label=f'Optimal τ = {optimal_threshold:.3f}')
    ax.scatter([optimal_threshold], [min_risk], color='green', s=100, zorder=5)
    
    ax.set_xlim(0, 1)
    ax.set_xlabel('Threshold')
    ax.set_ylabel(f'Normalized Risk (c_FP={c_fp}, c_FN={c_fn})')
    ax.set_title(title)
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_per_class_accuracy(
    accuracies: List[float],
    class_names: List[str],
    title: str = "Per-Class Accuracy",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 6)
) -> Any:
    """
    Plot bar chart of per-class accuracy.
    
    Args:
        accuracies: List of accuracy values per class
        class_names: List of class names
        title: Plot title
        save_path: Path to save figure (optional)
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    set_plot_style()
    
    fig, ax = plt.subplots(figsize=figsize)
    
    x = np.arange(len(class_names))
    colors = plt.cm.get_cmap('RdYlGn')(np.array(accuracies))
    
    bars = ax.bar(x, accuracies, color=colors, edgecolor='black')
    
    # Add value labels
    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{acc:.2f}', ha='center', va='bottom', fontsize=10)
    
    # Add mean line
    mean_acc = float(np.mean(accuracies))
    ax.axhline(y=mean_acc, color='blue', linestyle='--', 
               label=f'Mean = {mean_acc:.3f}')
    
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.set_ylim(0, 1.1)
    ax.set_xlabel('Class')
    ax.set_ylabel('Accuracy')
    ax.set_title(title)
    ax.legend(loc='upper right')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_score_distribution(
    scores: np.ndarray,
    labels: np.ndarray,
    class_names: List[str],
    title: str = "Score Distribution by Class",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 8)
) -> Any:
    """
    Plot distribution of confidence scores by true class.
    
    Args:
        scores: Confidence scores (max probability)
        labels: True labels
        class_names: List of class names
        title: Plot title
        save_path: Path to save figure (optional)
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    set_plot_style()
    
    fig, ax = plt.subplots(figsize=figsize)
    
    n_classes = len(class_names)
    
    for i, name in enumerate(class_names):
        class_scores = scores[labels == i]
        ax.hist(class_scores, bins=50, alpha=0.5, label=name, density=True)
    
    ax.set_xlabel('Confidence Score')
    ax.set_ylabel('Density')
    ax.set_title(title)
    ax.legend(loc='upper left')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_degradation_curve(
    param_values: List[float],
    metric_values: List[float],
    param_name: str = "Parameter",
    metric_name: str = "Accuracy",
    title: str = "Degradation Curve",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 6)
) -> Any:
    """
    Plot metric degradation as a function of perturbation parameter.
    
    Args:
        param_values: Parameter values (x-axis)
        metric_values: Metric values (y-axis)
        param_name: Name of the parameter
        metric_name: Name of the metric
        title: Plot title
        save_path: Path to save figure (optional)
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    set_plot_style()
    
    fig, ax = plt.subplots(figsize=figsize)
    
    ax.plot(param_values, metric_values, 'b-o', lw=2, markersize=8)
    
    # Add baseline reference
    ax.axhline(y=metric_values[0], color='green', linestyle='--', 
               alpha=0.7, label=f'Baseline = {metric_values[0]:.3f}')
    
    ax.set_xlabel(param_name)
    ax.set_ylabel(metric_name)
    ax.set_title(title)
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


if __name__ == "__main__":
    # Test visualization functions
    print("Testing visualization utilities...")
    
    # Generate dummy data
    np.random.seed(42)
    n_samples = 1000
    n_classes = 7
    class_names = ["White", "Black", "Indian", "East Asian", 
                   "Southeast Asian", "Middle Eastern", "Latino"]
    
    y_true = np.random.randint(0, n_classes, n_samples)
    y_proba = np.random.dirichlet(np.ones(n_classes), n_samples)
    y_pred = np.argmax(y_proba, axis=1)
    
    # Test confusion matrix
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    fig = plot_confusion_matrix(cm, class_names)
    print("Confusion matrix plot created")
    
    # Test ROC curve
    fig = plot_roc_curve(y_true, y_proba, class_names)
    print("ROC curve plot created")
    
    plt.close('all')
    print("All visualization tests passed!")
