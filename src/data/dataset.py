"""
FairFace Dataset Loading and Preprocessing

This module provides utilities for loading the FairFace dataset from HuggingFace
and preparing it for training race classification models.
"""

from io import BytesIO
from typing import Dict, List, Optional, Tuple, Callable
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import datasets


# Race class mapping
RACE_CLASSES = {
    0: "White",
    1: "Black", 
    2: "Indian",
    3: "East Asian",
    4: "Southeast Asian",
    5: "Middle Eastern",
    6: "Latino"
}

# Age class mapping (for reference)
AGE_CLASSES = {
    0: "0-2",
    1: "3-9",
    2: "10-19",
    3: "20-29",
    4: "30-39",
    5: "40-49",
    6: "50-59",
    7: "60-69",
    8: "70+"
}

# Gender class mapping (for reference)
GENDER_CLASSES = {
    0: "Male",
    1: "Female"
}


def bytes_to_pil(example_batch: Dict) -> Dict:
    """
    Convert image bytes to PIL Images.
    
    This is the transform function used with HuggingFace datasets
    to convert raw bytes to PIL Image objects.
    
    Args:
        example_batch: Dictionary containing 'img_bytes' key
        
    Returns:
        Dictionary with 'img' key containing PIL Images
    """
    example_batch['img'] = [
        Image.open(BytesIO(b)).convert('RGB') for b in example_batch.pop('img_bytes')
    ]
    return example_batch


def get_transforms(
    image_size: int = 224,
    is_training: bool = True,
    normalize_mean: List[float] = [0.485, 0.456, 0.406],
    normalize_std: List[float] = [0.229, 0.224, 0.225],
    augmentation_config: Optional[Dict] = None
) -> T.Compose:
    """
    Get image transforms for training or evaluation.
    
    Args:
        image_size: Target image size (square)
        is_training: Whether to apply training augmentations
        normalize_mean: Mean values for normalization
        normalize_std: Std values for normalization
        augmentation_config: Optional augmentation configuration
        
    Returns:
        Composed transforms
    """
    transforms_list = []
    
    # Resize
    transforms_list.append(T.Resize((image_size, image_size)))
    
    if is_training and augmentation_config:
        # Random horizontal flip
        if augmentation_config.get('horizontal_flip', False):
            transforms_list.append(T.RandomHorizontalFlip(p=0.5))
        
        # Random rotation
        rotation_degrees = augmentation_config.get('rotation_degrees', 0)
        if rotation_degrees > 0:
            transforms_list.append(T.RandomRotation(degrees=rotation_degrees))
        
        # Color jitter
        color_jitter = augmentation_config.get('color_jitter', {})
        if color_jitter:
            transforms_list.append(T.ColorJitter(
                brightness=color_jitter.get('brightness', 0),
                contrast=color_jitter.get('contrast', 0),
                saturation=color_jitter.get('saturation', 0),
                hue=color_jitter.get('hue', 0)
            ))
    
    # Convert to tensor
    transforms_list.append(T.ToTensor())
    
    # Normalize
    transforms_list.append(T.Normalize(mean=normalize_mean, std=normalize_std))
    
    return T.Compose(transforms_list)


class FairFaceDataset(Dataset):
    """
    PyTorch Dataset wrapper for FairFace dataset.
    
    This dataset provides face images with race, age, and gender labels.
    For this project, we focus on race classification (7 classes).
    
    Attributes:
        data: HuggingFace dataset split
        transform: Image transforms to apply
        target_attribute: Which attribute to use as target ('race', 'age', 'gender')
    """
    
    def __init__(
        self,
        data: datasets.Dataset,
        transform: Optional[Callable] = None,
        target_attribute: str = 'race'
    ):
        """
        Initialize FairFace dataset.
        
        Args:
            data: HuggingFace dataset split (already with bytes_to_pil transform)
            transform: Optional image transforms
            target_attribute: Target attribute for classification
        """
        self.data = data
        self.transform = transform
        self.target_attribute = target_attribute
        
        # Validate target attribute
        valid_attributes = ['race', 'age', 'gender']
        if target_attribute not in valid_attributes:
            raise ValueError(f"target_attribute must be one of {valid_attributes}")
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, Dict]:
        """
        Get a single sample.
        
        Args:
            idx: Sample index
            
        Returns:
            Tuple of (image_tensor, target_label, metadata_dict)
        """
        sample = self.data[idx]
        
        # Get image - handle different column names from different dataset sources
        if 'image' in sample:
            # HuggingFaceM4/FairFace format
            image = sample['image']
        elif 'img' in sample:
            # nateraw/fairface format with transform
            image = sample['img']
        elif 'img_bytes' in sample:
            # nateraw/fairface raw format
            image = Image.open(BytesIO(sample['img_bytes'])).convert('RGB')
        else:
            raise KeyError(f"Could not find image in sample. Keys: {sample.keys()}")
        
        # Ensure image is PIL Image
        if not isinstance(image, Image.Image):
            if hasattr(image, 'convert'):
                image = image.convert('RGB')
            else:
                raise TypeError(f"Unexpected image type: {type(image)}")
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        # Get target label
        target = sample[self.target_attribute]
        
        # Collect metadata
        metadata = {
            'race': sample.get('race', -1),
            'age': sample.get('age', -1),
            'gender': sample.get('gender', -1),
            'index': idx
        }
        
        return image, target, metadata
    
    def get_class_distribution(self) -> Dict[int, int]:
        """
        Get distribution of target classes.
        
        Returns:
            Dictionary mapping class index to count
        """
        distribution = {}
        for i in range(len(self.data)):
            label = self.data[i][self.target_attribute]
            distribution[label] = distribution.get(label, 0) + 1
        return distribution
    
    def get_class_weights(self) -> torch.Tensor:
        """
        Compute class weights for balanced training.
        
        Returns:
            Tensor of class weights (inverse frequency)
        """
        distribution = self.get_class_distribution()
        total = sum(distribution.values())
        num_classes = len(distribution)
        
        weights = []
        for i in range(num_classes):
            count = distribution.get(i, 1)
            weight = total / (num_classes * count)
            weights.append(weight)
        
        return torch.tensor(weights, dtype=torch.float32)


def load_fairface_dataset(cache_dir: Optional[str] = None) -> datasets.DatasetDict:
    """
    Load FairFace dataset from HuggingFace.
    
    Args:
        cache_dir: Optional cache directory for dataset
        
    Returns:
        DatasetDict with train and validation splits
    """
    # Try HuggingFaceM4/FairFace with config (padding ratio)
    # '0.25' means 25% padding around face, '1.25' means 125% padding
    try:
        ds = datasets.load_dataset('HuggingFaceM4/FairFace', '0.25', cache_dir=cache_dir)
        # This dataset has different column names, need to adapt
        # Columns: image, age, gender, race
        return ds
    except Exception as e:
        print(f"Warning: Could not load HuggingFaceM4/FairFace: {e}")
    
    # Fallback: try other FairFace sources
    try:
        ds = datasets.load_dataset('ethz/fairface', cache_dir=cache_dir)
        return ds
    except Exception as e:
        print(f"Warning: Could not load ethz/fairface: {e}")
    
    raise RuntimeError(
        "Could not load FairFace dataset. Please ensure you have internet access "
        "and the datasets library is up to date. You can also manually download "
        "the dataset from https://github.com/joojs/fairface"
    )


def get_dataloaders(
    config: Dict,
    cache_dir: Optional[str] = None
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test dataloaders.
    
    Args:
        config: Configuration dictionary with data and training settings
        cache_dir: Optional cache directory for dataset
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Load dataset
    ds = load_fairface_dataset(cache_dir)
    
    # Get config values
    data_config = config.get('data', {})
    training_config = config.get('training', {})
    eval_config = config.get('evaluation', {})
    
    image_size = data_config.get('image_size', 224)
    normalize = data_config.get('normalize', {})
    augmentation = data_config.get('augmentation', {})
    
    batch_size = training_config.get('batch_size', 32)
    eval_batch_size = eval_config.get('batch_size', 64)
    num_workers = training_config.get('num_workers', 4)
    
    # Create transforms
    train_transform = get_transforms(
        image_size=image_size,
        is_training=True,
        normalize_mean=normalize.get('mean', [0.485, 0.456, 0.406]),
        normalize_std=normalize.get('std', [0.229, 0.224, 0.225]),
        augmentation_config=augmentation
    )
    
    eval_transform = get_transforms(
        image_size=image_size,
        is_training=False,
        normalize_mean=normalize.get('mean', [0.485, 0.456, 0.406]),
        normalize_std=normalize.get('std', [0.229, 0.224, 0.225])
    )
    
    # Create datasets
    train_dataset = FairFaceDataset(ds['train'], transform=train_transform)
    val_dataset = FairFaceDataset(ds['validation'], transform=eval_transform)
    
    # FairFace doesn't have a separate test split, use validation as test
    test_dataset = FairFaceDataset(ds['validation'], transform=eval_transform)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


def collate_fn(batch: List[Tuple]) -> Tuple[torch.Tensor, torch.Tensor, List[Dict]]:
    """
    Custom collate function for DataLoader.
    
    Args:
        batch: List of (image, target, metadata) tuples
        
    Returns:
        Batched tensors and metadata list
    """
    images = torch.stack([item[0] for item in batch])
    targets = torch.tensor([item[1] for item in batch], dtype=torch.long)
    metadata = [item[2] for item in batch]
    
    return images, targets, metadata


if __name__ == "__main__":
    # Test dataset loading
    print("Loading FairFace dataset...")
    ds = load_fairface_dataset()
    
    print(f"Train samples: {len(ds['train'])}")
    print(f"Validation samples: {len(ds['validation'])}")
    
    # Test single sample
    sample = ds['train'][0]
    print(f"\nSample keys: {sample.keys()}")
    print(f"Image type: {type(sample['img'])}")
    print(f"Race: {RACE_CLASSES[sample['race']]}")
    print(f"Age: {AGE_CLASSES[sample['age']]}")
    print(f"Gender: {GENDER_CLASSES[sample['gender']]}")
