"""Dataset utilities for loading and preprocessing data"""

import os
import cv2
import numpy as np
from torch.utils.data import Dataset


class SegmentationDataset(Dataset):
    """Custom dataset for semantic segmentation"""
    
    def __init__(self, image_dir, mask_dir, image_size=256, transform=None):
        """
        Args:
            image_dir: Path to image directory
            mask_dir: Path to mask directory
            image_size: Size to resize images to
            transform: Torchvision transforms to apply
        """
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.image_size = image_size
        self.transform = transform
        
        # Get list of image files
        self.image_files = sorted([f for f in os.listdir(image_dir) 
                                   if f.endswith(('.jpg', '.jpeg', '.png'))])
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, index):
        # Load image
        img_name = self.image_files[index]
        img_path = os.path.join(self.image_dir, img_name)
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Could not load image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load corresponding mask
        mask_name = img_name.replace('.jpg', '.png').replace('.jpeg', '.png')
        mask_path = os.path.join(self.mask_dir, mask_name)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            # Fallback for mask name if exactly matching name isn't found
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
            print(f"Warning: Could not load mask: {mask_path}. Using empty mask.")
        
        # Resize
        image = cv2.resize(image, (self.image_size, self.image_size))
        mask = cv2.resize(mask, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)
        
        # Normalize image to [0, 1]
        image = image.astype(np.float32) / 255.0
        
        # Ensure mask is strictly binary (0.0 or 1.0)
        # Masks are often saved as 0 and 255
        mask = (mask > 127).astype(np.float32)
        
        # Convert to tensor format (C, H, W)
        image = np.transpose(image, (2, 0, 1))
        mask = np.expand_dims(mask, axis=0)
        
        # Apply transforms if provided
        if self.transform:
            image = self.transform(image)
        
        return image, mask


def get_data_loaders(train_img_dir, train_mask_dir, val_img_dir, val_mask_dir,
                     batch_size=16, num_workers=4, image_size=256):
    """
    Create data loaders for training and validation
    
    Args:
        train_img_dir: Training images directory
        train_mask_dir: Training masks directory
        val_img_dir: Validation images directory
        val_mask_dir: Validation masks directory
        batch_size: Batch size
        num_workers: Number of workers for data loading
        image_size: Input image size
    
    Returns:
        train_loader, val_loader
    """
    try:
        from torch.utils.data import DataLoader
        import torch
        
        train_dataset = SegmentationDataset(train_img_dir, train_mask_dir, 
                                           image_size=image_size)
        val_dataset = SegmentationDataset(val_img_dir, val_mask_dir, 
                                         image_size=image_size)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                                 shuffle=True, num_workers=num_workers)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, 
                               shuffle=False, num_workers=num_workers)
        
        return train_loader, val_loader
    except Exception as e:
        print(f"Error creating data loaders: {e}")
        return None, None
