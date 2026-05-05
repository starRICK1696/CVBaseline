"""
Race Classification Model Architecture

This module provides the neural network architecture for race classification
using pretrained CNN backbones with custom classification heads.
"""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class RaceClassifier(nn.Module):
    """
    Race classification model using pretrained CNN backbone.
    
    The model consists of:
    1. Pretrained feature extractor (ResNet, EfficientNet, etc.)
    2. Global average pooling
    3. Dropout for regularization
    4. Linear classification head
    
    Attributes:
        backbone: Pretrained CNN feature extractor
        classifier: Classification head
        num_classes: Number of output classes
    """
    
    def __init__(
        self,
        architecture: str = "resnet18",
        num_classes: int = 7,
        pretrained: bool = True,
        dropout: float = 0.5,
        freeze_backbone: bool = False
    ):
        """
        Initialize race classifier.
        
        Args:
            architecture: Backbone architecture name
            num_classes: Number of race classes
            pretrained: Whether to use pretrained weights
            dropout: Dropout probability
            freeze_backbone: Whether to freeze backbone weights
        """
        super().__init__()
        
        self.architecture = architecture
        self.num_classes = num_classes
        self.dropout_prob = dropout
        
        # Create backbone
        self.backbone, self.feature_dim = self._create_backbone(
            architecture, pretrained
        )
        
        # Optionally freeze backbone
        if freeze_backbone:
            self._freeze_backbone()
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(self.feature_dim, num_classes)
        )
        
        # Initialize classifier weights
        self._init_classifier()
    
    def _create_backbone(
        self, 
        architecture: str, 
        pretrained: bool
    ) -> Tuple[nn.Module, int]:
        """
        Create backbone feature extractor.
        
        Args:
            architecture: Architecture name
            pretrained: Whether to use pretrained weights
            
        Returns:
            Tuple of (backbone_module, feature_dimension)
        """
        weights = "IMAGENET1K_V1" if pretrained else None
        
        if architecture == "resnet18":
            model = models.resnet18(weights=weights)
            feature_dim = model.fc.in_features
            model.fc = nn.Identity()
            
        elif architecture == "resnet34":
            model = models.resnet34(weights=weights)
            feature_dim = model.fc.in_features
            model.fc = nn.Identity()
            
        elif architecture == "resnet50":
            model = models.resnet50(weights=weights)
            feature_dim = model.fc.in_features
            model.fc = nn.Identity()
            
        elif architecture == "efficientnet_b0":
            model = models.efficientnet_b0(weights=weights)
            feature_dim = model.classifier[1].in_features
            model.classifier = nn.Identity()
            
        elif architecture == "efficientnet_b1":
            model = models.efficientnet_b1(weights=weights)
            feature_dim = model.classifier[1].in_features
            model.classifier = nn.Identity()
            
        elif architecture == "mobilenet_v3_small":
            model = models.mobilenet_v3_small(weights=weights)
            feature_dim = model.classifier[0].in_features
            model.classifier = nn.Identity()
            
        elif architecture == "mobilenet_v3_large":
            model = models.mobilenet_v3_large(weights=weights)
            feature_dim = model.classifier[0].in_features
            model.classifier = nn.Identity()
            
        else:
            raise ValueError(f"Unknown architecture: {architecture}")
        
        return model, feature_dim
    
    def _freeze_backbone(self):
        """Freeze backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def _unfreeze_backbone(self):
        """Unfreeze backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = True
    
    def _init_classifier(self):
        """Initialize classifier weights."""
        for module in self.classifier.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, 3, H, W)
            
        Returns:
            Logits tensor of shape (batch_size, num_classes)
        """
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get class probabilities.
        
        Args:
            x: Input tensor
            
        Returns:
            Probability tensor of shape (batch_size, num_classes)
        """
        logits = self.forward(x)
        return F.softmax(logits, dim=1)
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get predicted class labels.
        
        Args:
            x: Input tensor
            
        Returns:
            Predicted labels of shape (batch_size,)
        """
        logits = self.forward(x)
        return torch.argmax(logits, dim=1)
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features before classification head.
        
        Args:
            x: Input tensor
            
        Returns:
            Feature tensor of shape (batch_size, feature_dim)
        """
        return self.backbone(x)
    
    def get_confidence(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get predictions with confidence scores.
        
        Args:
            x: Input tensor
            
        Returns:
            Tuple of (predicted_labels, confidence_scores)
        """
        probs = self.predict_proba(x)
        confidence, predictions = torch.max(probs, dim=1)
        return predictions, confidence


def create_model(config: Dict) -> RaceClassifier:
    """
    Create model from configuration.
    
    Args:
        config: Configuration dictionary with model settings
        
    Returns:
        Initialized RaceClassifier model
    """
    model_config = config.get('model', {})
    
    model = RaceClassifier(
        architecture=model_config.get('architecture', 'resnet18'),
        num_classes=model_config.get('num_classes', 7),
        pretrained=model_config.get('pretrained', True),
        dropout=model_config.get('dropout', 0.5),
        freeze_backbone=model_config.get('freeze_backbone', False)
    )
    
    return model


def load_checkpoint(
    model: RaceClassifier,
    checkpoint_path: str,
    device: torch.device = torch.device('cpu')
) -> Dict:
    """
    Load model checkpoint.
    
    Args:
        model: Model to load weights into
        checkpoint_path: Path to checkpoint file
        device: Device to load checkpoint to
        
    Returns:
        Checkpoint dictionary with training state
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    return checkpoint


def save_checkpoint(
    model: RaceClassifier,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict,
    checkpoint_path: str
):
    """
    Save model checkpoint.
    
    Args:
        model: Model to save
        optimizer: Optimizer state to save
        epoch: Current epoch number
        metrics: Dictionary of metrics
        checkpoint_path: Path to save checkpoint
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics
    }
    torch.save(checkpoint, checkpoint_path)


if __name__ == "__main__":
    # Test model creation
    print("Testing RaceClassifier...")
    
    model = RaceClassifier(
        architecture="resnet18",
        num_classes=7,
        pretrained=True,
        dropout=0.5
    )
    
    print(f"Model architecture: {model.architecture}")
    print(f"Feature dimension: {model.feature_dim}")
    print(f"Number of classes: {model.num_classes}")
    
    # Test forward pass
    x = torch.randn(4, 3, 224, 224)
    logits = model(x)
    print(f"\nInput shape: {x.shape}")
    print(f"Output shape: {logits.shape}")
    
    # Test predictions
    probs = model.predict_proba(x)
    preds = model.predict(x)
    print(f"Probabilities shape: {probs.shape}")
    print(f"Predictions shape: {preds.shape}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
