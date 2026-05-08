"""
Training Script for Race Classification Model

This script implements the training pipeline for the FairFace race classification
baseline model, including data loading, training loop, validation, and checkpointing.
"""

import os
import sys
import json
import argparse
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset import get_dataloaders, RACE_CLASSES
from src.models.classifier import RaceClassifier, create_model, save_checkpoint
from src.utils.metrics import compute_metrics


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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


def create_optimizer(model: nn.Module, config: Dict) -> optim.Optimizer:
    """Create optimizer from configuration."""
    opt_config = config.get('training', {}).get('optimizer', {})
    opt_name = opt_config.get('name', 'Adam')
    lr = opt_config.get('lr', 0.001)
    weight_decay = opt_config.get('weight_decay', 0.0001)
    
    if opt_name == 'Adam':
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif opt_name == 'AdamW':
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif opt_name == 'SGD':
        momentum = opt_config.get('momentum', 0.9)
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum, 
                             weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {opt_name}")
    
    return optimizer


def create_scheduler(optimizer: optim.Optimizer, config: Dict) -> Any:
    """Create learning rate scheduler from configuration."""
    sched_config = config.get('training', {}).get('scheduler', {})
    sched_name = sched_config.get('name', 'StepLR')
    
    if sched_name == 'StepLR':
        step_size = sched_config.get('step_size', 5)
        gamma = sched_config.get('gamma', 0.1)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    elif sched_name == 'CosineAnnealingLR':
        T_max = sched_config.get('T_max', 10)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_max)
    elif sched_name == 'ReduceLROnPlateau':
        patience = sched_config.get('patience', 3)
        factor = sched_config.get('factor', 0.1)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=patience, 
                                                         factor=factor, mode='max')
    elif sched_name is None or sched_name == 'None':
        scheduler = None
    else:
        raise ValueError(f"Unknown scheduler: {sched_name}")
    
    return scheduler


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int,
    log_interval: int = 100
) -> Dict:
    """
    Train for one epoch.
    
    Args:
        model: Model to train
        train_loader: Training data loader
        criterion: Loss function
        optimizer: Optimizer
        device: Device to use
        epoch: Current epoch number
        log_interval: How often to log progress
        
    Returns:
        Dictionary of training metrics
    """
    model.train()
    
    total_loss = 0.0
    correct = 0
    total = 0
    
    all_preds = []
    all_labels = []
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train]")
    
    for batch_idx, (images, labels, _) in enumerate(pbar):
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100.*correct/total:.2f}%'
        })
    
    # Compute epoch metrics
    avg_loss = total_loss / total
    accuracy = correct / total
    
    metrics = {
        'loss': avg_loss,
        'accuracy': accuracy
    }
    
    return metrics


def validate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epoch: int
) -> Tuple[Dict, np.ndarray, np.ndarray, np.ndarray]:
    """
    Validate model.
    
    Args:
        model: Model to validate
        val_loader: Validation data loader
        criterion: Loss function
        device: Device to use
        epoch: Current epoch number
        
    Returns:
        Tuple of (metrics_dict, predictions, labels, probabilities)
    """
    model.eval()
    
    total_loss = 0.0
    correct = 0
    total = 0
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc=f"Epoch {epoch} [Val]")
        
        for images, labels, _ in pbar:
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Get probabilities
            probs = torch.softmax(outputs, dim=1)
            
            # Statistics
            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
    
    # Convert to numpy arrays
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Compute metrics
    avg_loss = total_loss / total
    
    class_names = list(RACE_CLASSES.values())
    detailed_metrics = compute_metrics(all_labels, all_preds, all_probs, class_names)
    
    metrics = {
        'loss': avg_loss,
        'accuracy': detailed_metrics['accuracy'],
        'f1_macro': detailed_metrics['f1_macro'],
        'precision_macro': detailed_metrics['precision_macro'],
        'recall_macro': detailed_metrics['recall_macro'],
        'accuracy_min': detailed_metrics['accuracy_min'],
        'accuracy_max': detailed_metrics['accuracy_max'],
        'accuracy_gap': detailed_metrics['accuracy_gap']
    }
    
    return metrics, all_preds, all_labels, all_probs


class EarlyStopping:
    """Early stopping handler."""
    
    def __init__(self, patience: int = 5, min_delta: float = 0.001, mode: str = 'max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
    
    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.mode == 'max':
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta
        
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop


def train(config: Dict, args: argparse.Namespace):
    """
    Main training function.
    
    Args:
        config: Configuration dictionary
        args: Command line arguments
    """
    # Setup
    exp_config = config.get('experiment', {})
    training_config = config.get('training', {})
    output_config = config.get('output', {})
    
    seed = args.seed if args.seed else exp_config.get('seed', 42)
    set_seed(seed)
    
    device = get_device()
    
    # Create output directories
    run_dir = Path(output_config.get('run_dir', 'runs/baseline'))
    run_dir.mkdir(parents=True, exist_ok=True)
    
    # Save config
    with open(run_dir / 'config.yaml', 'w') as f:
        yaml.dump(config, f)
    
    # Setup tensorboard
    writer = None
    if output_config.get('tensorboard', True):
        writer = SummaryWriter(log_dir=str(run_dir / 'tensorboard'))
    
    # Load data
    print("\nLoading data...")
    train_loader, val_loader, _ = get_dataloaders(config)
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    
    # Create model
    print("\nCreating model...")
    model = create_model(config)
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Loss function
    criterion = nn.CrossEntropyLoss()
    
    # Optimizer and scheduler
    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config)
    
    # Early stopping
    es_config = training_config.get('early_stopping', {})
    early_stopping = EarlyStopping(
        patience=es_config.get('patience', 5),
        min_delta=es_config.get('min_delta', 0.001),
        mode='max'
    )
    
    # Training loop
    epochs = args.epochs if args.epochs else training_config.get('epochs', 15)
    best_val_acc = 0.0
    history = {'train': [], 'val': []}
    
    print(f"\nStarting training for {epochs} epochs...")
    print("=" * 60)
    
    for epoch in range(1, epochs + 1):
        # Train
        train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch,
            log_interval=output_config.get('log_interval', 100)
        )
        
        # Validate
        val_metrics, val_preds, val_labels, val_probs = validate(
            model, val_loader, criterion, device, epoch
        )
        
        # Update scheduler
        if scheduler is not None:
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_metrics['accuracy'])
            else:
                scheduler.step()
        
        # Log metrics
        history['train'].append(train_metrics)
        history['val'].append(val_metrics)
        
        if writer:
            writer.add_scalar('Loss/train', train_metrics['loss'], epoch)
            writer.add_scalar('Loss/val', val_metrics['loss'], epoch)
            writer.add_scalar('Accuracy/train', train_metrics['accuracy'], epoch)
            writer.add_scalar('Accuracy/val', val_metrics['accuracy'], epoch)
            writer.add_scalar('F1/val', val_metrics['f1_macro'], epoch)
            writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)
        
        # Print epoch summary
        print(f"\nEpoch {epoch}/{epochs}")
        print(f"  Train Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.4f}")
        print(f"  Val Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']:.4f}")
        print(f"  Val F1: {val_metrics['f1_macro']:.4f}, Gap: {val_metrics['accuracy_gap']:.4f}")
        print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Save best model
        if val_metrics['accuracy'] > best_val_acc:
            best_val_acc = val_metrics['accuracy']
            if training_config.get('save_best', True):
                save_checkpoint(
                    model, optimizer, epoch, val_metrics,
                    str(run_dir / 'best_model.pth')
                )
                print(f"  Saved best model (acc: {best_val_acc:.4f})")
        
        # Early stopping check
        if early_stopping(val_metrics['accuracy']):
            print(f"\nEarly stopping triggered at epoch {epoch}")
            break
    
    # Save final model
    if training_config.get('save_last', True):
        save_checkpoint(
            model, optimizer, epoch, val_metrics,
            str(run_dir / 'last_model.pth')
        )
    
    # Save training history
    with open(run_dir / 'history.json', 'w') as f:
        json.dump(history, f, indent=2)
    
    # Save final results
    results = {
        'best_val_accuracy': best_val_acc,
        'final_val_accuracy': val_metrics['accuracy'],
        'final_val_f1': val_metrics['f1_macro'],
        'final_val_loss': val_metrics['loss'],
        'accuracy_gap': val_metrics['accuracy_gap'],
        'epochs_trained': epoch,
        'seed': seed,
        'timestamp': datetime.now().isoformat()
    }
    
    with open(run_dir / 'result.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    if writer:
        writer.close()
    
    print("\n" + "=" * 60)
    print("Training completed!")
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    print(f"Results saved to: {run_dir}")
    
    return model, history, results


def main():
    print(1)
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Train race classification model')
    parser.add_argument('--config', type=str, default='configs/baseline.yaml',
                       help='Path to configuration file')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Number of epochs (overrides config)')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='Batch size (overrides config)')
    parser.add_argument('--lr', type=float, default=None,
                       help='Learning rate (overrides config)')
    parser.add_argument('--seed', type=int, default=None,
                       help='Random seed (overrides config)')
    parser.add_argument('--run_dir', type=str, default=None,
                       help='Output directory (overrides config)')
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Override config with command line arguments
    if args.batch_size:
        config['training']['batch_size'] = args.batch_size
    if args.lr:
        config['training']['optimizer']['lr'] = args.lr
    if args.run_dir:
        config['output']['run_dir'] = args.run_dir
    
    # Train
    train(config, args)


if __name__ == '__main__':
    main()
