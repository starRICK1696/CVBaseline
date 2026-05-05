"""
Stress Testing Script

This script implements stress testing for the race classification model,
evaluating robustness to various perturbations and distribution shifts
as required by Seminar 3.
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Callable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.transforms import functional as TF
from PIL import Image, ImageFilter, ImageEnhance
from tqdm import tqdm
import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset import get_dataloaders, RACE_CLASSES, FairFaceDataset
from src.models.classifier import RaceClassifier, create_model, load_checkpoint
from src.utils.metrics import compute_metrics, compute_calibration_metrics
from src.utils.visualization import plot_degradation_curve


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def get_device() -> torch.device:
    """Get available device."""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ============================================================================
# Perturbation Functions
# ============================================================================

class GaussianNoise:
    """Add Gaussian noise to image."""
    
    def __init__(self, std: float = 0.1):
        self.std = std
    
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if self.std == 0:
            return img
        noise = torch.randn_like(img) * self.std
        return torch.clamp(img + noise, 0, 1)


class GaussianBlur:
    """Apply Gaussian blur."""
    
    def __init__(self, kernel_size: int = 5):
        self.kernel_size = kernel_size
    
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if self.kernel_size <= 1:
            return img
        # Ensure kernel size is odd
        k = self.kernel_size if self.kernel_size % 2 == 1 else self.kernel_size + 1
        return T.GaussianBlur(kernel_size=k)(img)


class BrightnessShift:
    """Adjust brightness."""
    
    def __init__(self, factor: float = 1.0):
        self.factor = factor
    
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        return torch.clamp(img * self.factor, 0, 1)


class ContrastShift:
    """Adjust contrast."""
    
    def __init__(self, factor: float = 1.0):
        self.factor = factor
    
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        mean = img.mean(dim=(-2, -1), keepdim=True)
        return torch.clamp((img - mean) * self.factor + mean, 0, 1)


class SaturationShift:
    """Adjust saturation."""
    
    def __init__(self, factor: float = 1.0):
        self.factor = factor
    
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        # Convert to grayscale
        gray = 0.299 * img[0] + 0.587 * img[1] + 0.114 * img[2]
        gray = gray.unsqueeze(0).expand_as(img)
        return torch.clamp(gray + (img - gray) * self.factor, 0, 1)


class RotationTransform:
    """Apply rotation."""
    
    def __init__(self, angle: float = 0):
        self.angle = angle
    
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if self.angle == 0:
            return img
        return TF.rotate(img, self.angle)


class ScaleTransform:
    """Apply scaling."""
    
    def __init__(self, factor: float = 1.0):
        self.factor = factor
    
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if self.factor == 1.0:
            return img
        _, h, w = img.shape
        new_h, new_w = int(h * self.factor), int(w * self.factor)
        
        # Resize
        resized = F.interpolate(
            img.unsqueeze(0), size=(new_h, new_w), mode='bilinear', align_corners=False
        ).squeeze(0)
        
        # Crop or pad to original size
        if self.factor > 1:
            # Center crop
            start_h = (new_h - h) // 2
            start_w = (new_w - w) // 2
            return resized[:, start_h:start_h+h, start_w:start_w+w]
        else:
            # Center pad
            pad_h = (h - new_h) // 2
            pad_w = (w - new_w) // 2
            padded = torch.zeros_like(img)
            padded[:, pad_h:pad_h+new_h, pad_w:pad_w+new_w] = resized
            return padded


class JPEGCompression:
    """Simulate JPEG compression artifacts."""
    
    def __init__(self, quality: int = 90):
        self.quality = quality
    
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if self.quality >= 100:
            return img
        
        # Convert to PIL, compress, convert back
        from io import BytesIO
        
        # Denormalize if needed (assuming [0,1] range)
        img_np = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        pil_img = Image.fromarray(img_np)
        
        # Compress
        buffer = BytesIO()
        pil_img.save(buffer, format='JPEG', quality=self.quality)
        buffer.seek(0)
        compressed = Image.open(buffer)
        
        # Convert back
        img_compressed = torch.from_numpy(
            np.array(compressed).astype(np.float32) / 255.0
        ).permute(2, 0, 1)
        
        return img_compressed


class SaltPepperNoise:
    """Add salt and pepper noise."""
    
    def __init__(self, prob: float = 0.01):
        self.prob = prob
    
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if self.prob == 0:
            return img
        
        noise = torch.rand_like(img)
        salt = noise < self.prob / 2
        pepper = noise > 1 - self.prob / 2
        
        img = img.clone()
        img[salt] = 1.0
        img[pepper] = 0.0
        
        return img


# ============================================================================
# Stress Test Runner
# ============================================================================

def evaluate_with_perturbation(
    model: nn.Module,
    data_loader: DataLoader,
    perturbation: Callable,
    device: torch.device,
    normalize_mean: List[float],
    normalize_std: List[float]
) -> Dict:
    """
    Evaluate model with a specific perturbation applied.
    
    Args:
        model: Model to evaluate
        data_loader: Data loader
        perturbation: Perturbation function to apply
        device: Device to use
        normalize_mean: Normalization mean
        normalize_std: Normalization std
        
    Returns:
        Dictionary of metrics
    """
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    # Create denormalization and renormalization transforms
    mean = torch.tensor(normalize_mean).view(3, 1, 1)
    std = torch.tensor(normalize_std).view(3, 1, 1)
    
    with torch.no_grad():
        for images, labels, _ in data_loader:
            # Denormalize
            images_denorm = images * std + mean
            
            # Apply perturbation
            perturbed = torch.stack([perturbation(img) for img in images_denorm])
            
            # Renormalize
            perturbed = (perturbed - mean) / std
            
            # Forward pass
            perturbed = perturbed.to(device)
            outputs = model(perturbed)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
    
    # Compute metrics
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    class_names = list(RACE_CLASSES.values())
    metrics = compute_metrics(all_labels, all_preds, all_probs, class_names)
    
    return metrics


def run_stress_tests(config: Dict, args: argparse.Namespace):
    """
    Run comprehensive stress tests.
    
    Args:
        config: Configuration dictionary
        args: Command line arguments
    """
    device = get_device()
    
    # Setup paths
    output_config = config.get('output', {})
    stress_config = config.get('stress_test', {})
    data_config = config.get('data', {})
    
    run_dir = Path(args.run_dir if args.run_dir else output_config.get('run_dir', 'runs/baseline'))
    reports_dir = Path(output_config.get('reports_dir', 'reports'))
    figures_dir = Path(output_config.get('figures_dir', 'reports/figures'))
    
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    # Normalization parameters
    normalize = data_config.get('normalize', {})
    normalize_mean = normalize.get('mean', [0.485, 0.456, 0.406])
    normalize_std = normalize.get('std', [0.229, 0.224, 0.225])
    
    # Load data
    print("\nLoading data...")
    _, val_loader, _ = get_dataloaders(config)
    
    # Load model
    print("\nLoading model...")
    model = create_model(config)
    checkpoint_path = args.checkpoint if args.checkpoint else str(run_dir / 'best_model.pth')
    load_checkpoint(model, checkpoint_path, device)
    model = model.to(device)
    
    print("\n" + "=" * 60)
    print("STRESS TESTING")
    print("=" * 60)
    
    results = {}
    
    # 1. Baseline (no perturbation)
    print("\n1. Evaluating baseline (no perturbation)...")
    baseline_metrics = evaluate_with_perturbation(
        model, val_loader, lambda x: x, device, normalize_mean, normalize_std
    )
    results['baseline'] = {
        'accuracy': baseline_metrics['accuracy'],
        'f1_macro': baseline_metrics['f1_macro'],
        'accuracy_gap': baseline_metrics['accuracy_gap']
    }
    print(f"   Accuracy: {baseline_metrics['accuracy']:.4f}")
    
    # 2. Gaussian Noise
    print("\n2. Testing Gaussian noise robustness...")
    noise_stds = stress_config.get('noise', {}).get('gaussian', {}).get('std', [0.0, 0.05, 0.1, 0.15, 0.2])
    noise_results = []
    
    for std in tqdm(noise_stds, desc="Gaussian noise"):
        metrics = evaluate_with_perturbation(
            model, val_loader, GaussianNoise(std), device, normalize_mean, normalize_std
        )
        noise_results.append({
            'parameter': std,
            'accuracy': metrics['accuracy'],
            'f1_macro': metrics['f1_macro'],
            'accuracy_gap': metrics['accuracy_gap']
        })
    
    results['gaussian_noise'] = noise_results
    
    # Plot degradation curve
    plot_degradation_curve(
        [r['parameter'] for r in noise_results],
        [r['accuracy'] for r in noise_results],
        param_name="Noise Std",
        metric_name="Accuracy",
        title="Accuracy vs Gaussian Noise",
        save_path=str(figures_dir / 'degradation_gaussian_noise.png')
    )
    
    # 3. Gaussian Blur
    print("\n3. Testing blur robustness...")
    blur_kernels = stress_config.get('blur', {}).get('gaussian', {}).get('kernel_sizes', [1, 3, 5, 7, 9])
    blur_results = []
    
    for kernel in tqdm(blur_kernels, desc="Gaussian blur"):
        metrics = evaluate_with_perturbation(
            model, val_loader, GaussianBlur(kernel), device, normalize_mean, normalize_std
        )
        blur_results.append({
            'parameter': kernel,
            'accuracy': metrics['accuracy'],
            'f1_macro': metrics['f1_macro'],
            'accuracy_gap': metrics['accuracy_gap']
        })
    
    results['gaussian_blur'] = blur_results
    
    plot_degradation_curve(
        [r['parameter'] for r in blur_results],
        [r['accuracy'] for r in blur_results],
        param_name="Kernel Size",
        metric_name="Accuracy",
        title="Accuracy vs Gaussian Blur",
        save_path=str(figures_dir / 'degradation_gaussian_blur.png')
    )
    
    # 4. Brightness
    print("\n4. Testing brightness robustness...")
    brightness_factors = stress_config.get('photometric', {}).get('brightness', {}).get('factors', [0.5, 0.75, 1.0, 1.25, 1.5])
    brightness_results = []
    
    for factor in tqdm(brightness_factors, desc="Brightness"):
        metrics = evaluate_with_perturbation(
            model, val_loader, BrightnessShift(factor), device, normalize_mean, normalize_std
        )
        brightness_results.append({
            'parameter': factor,
            'accuracy': metrics['accuracy'],
            'f1_macro': metrics['f1_macro'],
            'accuracy_gap': metrics['accuracy_gap']
        })
    
    results['brightness'] = brightness_results
    
    plot_degradation_curve(
        [r['parameter'] for r in brightness_results],
        [r['accuracy'] for r in brightness_results],
        param_name="Brightness Factor",
        metric_name="Accuracy",
        title="Accuracy vs Brightness",
        save_path=str(figures_dir / 'degradation_brightness.png')
    )
    
    # 5. Contrast
    print("\n5. Testing contrast robustness...")
    contrast_factors = stress_config.get('photometric', {}).get('contrast', {}).get('factors', [0.5, 0.75, 1.0, 1.25, 1.5])
    contrast_results = []
    
    for factor in tqdm(contrast_factors, desc="Contrast"):
        metrics = evaluate_with_perturbation(
            model, val_loader, ContrastShift(factor), device, normalize_mean, normalize_std
        )
        contrast_results.append({
            'parameter': factor,
            'accuracy': metrics['accuracy'],
            'f1_macro': metrics['f1_macro'],
            'accuracy_gap': metrics['accuracy_gap']
        })
    
    results['contrast'] = contrast_results
    
    plot_degradation_curve(
        [r['parameter'] for r in contrast_results],
        [r['accuracy'] for r in contrast_results],
        param_name="Contrast Factor",
        metric_name="Accuracy",
        title="Accuracy vs Contrast",
        save_path=str(figures_dir / 'degradation_contrast.png')
    )
    
    # 6. Rotation
    print("\n6. Testing rotation robustness...")
    rotation_angles = stress_config.get('geometric', {}).get('rotation', {}).get('angles', [-30, -20, -10, 0, 10, 20, 30])
    rotation_results = []
    
    for angle in tqdm(rotation_angles, desc="Rotation"):
        metrics = evaluate_with_perturbation(
            model, val_loader, RotationTransform(angle), device, normalize_mean, normalize_std
        )
        rotation_results.append({
            'parameter': angle,
            'accuracy': metrics['accuracy'],
            'f1_macro': metrics['f1_macro'],
            'accuracy_gap': metrics['accuracy_gap']
        })
    
    results['rotation'] = rotation_results
    
    plot_degradation_curve(
        [r['parameter'] for r in rotation_results],
        [r['accuracy'] for r in rotation_results],
        param_name="Rotation Angle (degrees)",
        metric_name="Accuracy",
        title="Accuracy vs Rotation",
        save_path=str(figures_dir / 'degradation_rotation.png')
    )
    
    # 7. JPEG Compression
    print("\n7. Testing JPEG compression robustness...")
    jpeg_qualities = stress_config.get('compression', {}).get('jpeg_quality', [10, 30, 50, 70, 90, 100])
    jpeg_results = []
    
    for quality in tqdm(jpeg_qualities, desc="JPEG compression"):
        metrics = evaluate_with_perturbation(
            model, val_loader, JPEGCompression(quality), device, normalize_mean, normalize_std
        )
        jpeg_results.append({
            'parameter': quality,
            'accuracy': metrics['accuracy'],
            'f1_macro': metrics['f1_macro'],
            'accuracy_gap': metrics['accuracy_gap']
        })
    
    results['jpeg_compression'] = jpeg_results
    
    plot_degradation_curve(
        [r['parameter'] for r in jpeg_results],
        [r['accuracy'] for r in jpeg_results],
        param_name="JPEG Quality",
        metric_name="Accuracy",
        title="Accuracy vs JPEG Compression",
        save_path=str(figures_dir / 'degradation_jpeg.png')
    )
    
    # Save all results
    print("\nSaving results...")
    
    with open(reports_dir / 'stress_test_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # Create summary DataFrame
    summary_data = []
    for test_name, test_results in results.items():
        if test_name == 'baseline':
            summary_data.append({
                'test': test_name,
                'parameter': 'N/A',
                'accuracy': test_results['accuracy'],
                'f1_macro': test_results['f1_macro'],
                'accuracy_gap': test_results['accuracy_gap']
            })
        else:
            for r in test_results:
                summary_data.append({
                    'test': test_name,
                    'parameter': r['parameter'],
                    'accuracy': r['accuracy'],
                    'f1_macro': r['f1_macro'],
                    'accuracy_gap': r['accuracy_gap']
                })
    
    df_summary = pd.DataFrame(summary_data)
    df_summary.to_csv(reports_dir / 'stress_test_summary.csv', index=False)
    
    # Print summary
    print("\n" + "=" * 60)
    print("STRESS TEST SUMMARY")
    print("=" * 60)
    
    baseline_acc = results['baseline']['accuracy']
    print(f"\nBaseline accuracy: {baseline_acc:.4f}")
    
    print("\nWorst-case accuracy by perturbation type:")
    for test_name, test_results in results.items():
        if test_name == 'baseline':
            continue
        worst_acc = min(r['accuracy'] for r in test_results)
        worst_param = [r['parameter'] for r in test_results if r['accuracy'] == worst_acc][0]
        degradation = baseline_acc - worst_acc
        print(f"  {test_name}: {worst_acc:.4f} (param={worst_param}, degradation={degradation:.4f})")
    
    print(f"\nResults saved to: {reports_dir}")
    print(f"Figures saved to: {figures_dir}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Run stress tests on race classification model')
    parser.add_argument('--config', type=str, default='configs/baseline.yaml',
                       help='Path to configuration file')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to model checkpoint')
    parser.add_argument('--run_dir', type=str, default=None,
                       help='Run directory containing checkpoint')
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Run stress tests
    run_stress_tests(config, args)


if __name__ == '__main__':
    main()
