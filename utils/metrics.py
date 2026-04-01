"""
GPU-optimized evaluation metrics for semantic segmentation.
All metrics are PyTorch-based and fully GPU-compatible.
"""

import torch
import torch.nn.functional as F


class DiceCoefficient:
    """Dice coefficient metric (GPU-compatible)"""
    
    @staticmethod
    def compute(pred, target, smooth=1e-5):
        """
        Compute Dice coefficient.
        
        Args:
            pred: Predicted mask (B, C, H, W) - should be sigmoid output or binary
            target: Target mask (B, C, H, W)
            smooth: Smoothing constant to avoid division by zero
        
        Returns:
            Dice coefficient value (scalar tensor or float)
        """
        assert pred.shape == target.shape, "Prediction and target shapes must match"
        
        # Ensure predictions are between 0 and 1
        pred = torch.clamp(pred, 0, 1)
        
        # Compute intersection and union
        intersection = torch.sum(pred * target, dim=(0, 2, 3))
        pred_sum = torch.sum(pred, dim=(0, 2, 3))
        target_sum = torch.sum(target, dim=(0, 2, 3))
        
        # Dice formula
        dice = (2.0 * intersection + smooth) / (pred_sum + target_sum + smooth)
        
        # Return mean across channels
        return dice.mean().item()


class IoU:
    """Intersection over Union (Jaccard Index) metric (GPU-compatible)"""
    
    @staticmethod
    def compute(pred, target, smooth=1e-5):
        """
        Compute IoU (Jaccard Index).
        
        Args:
            pred: Predicted mask (B, C, H, W) - should be sigmoid output or binary
            target: Target mask (B, C, H, W)
            smooth: Smoothing constant to avoid division by zero
        
        Returns:
            IoU value (scalar tensor or float)
        """
        assert pred.shape == target.shape, "Prediction and target shapes must match"
        
        # Ensure predictions are between 0 and 1
        pred = torch.clamp(pred, 0, 1)
        
        # Compute intersection and union
        intersection = torch.sum(pred * target, dim=(0, 2, 3))
        pred_sum = torch.sum(pred, dim=(0, 2, 3))
        target_sum = torch.sum(target, dim=(0, 2, 3))
        union = pred_sum + target_sum - intersection
        
        # IoU formula (Jaccard Index)
        iou = (intersection + smooth) / (union + smooth)
        
        # Return mean across channels
        return iou.mean().item()


class F1Score:
    """F1 Score metric (GPU-compatible)"""
    
    @staticmethod
    def compute(pred, target, threshold=0.5, smooth=1e-5):
        """
        Compute F1 Score (binary classification metric).
        
        Args:
            pred: Predicted mask (B, C, H, W) - probabilities
            target: Target mask (B, C, H, W) - binary
            threshold: Threshold for binarization
            smooth: Smoothing constant
        
        Returns:
            F1 Score value
        """
        # Binarize predictions
        pred_binary = (pred > threshold).float()
        
        # True positives, false positives, false negatives
        tp = torch.sum(pred_binary * target)
        fp = torch.sum(pred_binary * (1 - target))
        fn = torch.sum((1 - pred_binary) * target)
        
        # Precision and recall
        precision = tp / (tp + fp + smooth)
        recall = tp / (tp + fn + smooth)
        
        # F1 Score
        f1 = 2 * (precision * recall) / (precision + recall + smooth)
        
        return f1.item()


class SegmentationMetrics:
    """Collection of segmentation metrics (GPU-compatible)"""
    
    @staticmethod
    def compute_batch_metrics(pred, target, threshold=0.5):
        """
        Compute multiple metrics for a batch.
        
        Args:
            pred: Predicted masks (B, C, H, W)
            target: Target masks (B, C, H, W)
            threshold: Threshold for binary conversion
        
        Returns:
            Dictionary with all metrics
        """
        # Ensure tensors are on same device and properly formatted
        if not isinstance(pred, torch.Tensor):
            pred = torch.from_numpy(pred).float()
        if not isinstance(target, torch.Tensor):
            target = torch.from_numpy(target).float()
        
        metrics = {
            'dice': DiceCoefficient.compute(pred, target),
            'iou': IoU.compute(pred, target),
            'f1': F1Score.compute(pred, target, threshold=threshold),
        }
        
        return metrics


# ============================================================================
# LOSS FUNCTIONS (GPU-optimized)
# ============================================================================

def dice_loss(pred, target, smooth=1e-5):
    """
    Dice Loss (1 - Dice Coefficient).
    
    Args:
        pred: Predicted logits or probabilities (B, C, H, W)
        target: Target binary masks (B, C, H, W)
        smooth: Smoothing constant
    
    Returns:
        Scalar loss value
    """
    # Ensure predictions are probabilities
    if pred.max() > 1.0:
        pred = torch.sigmoid(pred)
    else:
        pred = torch.clamp(pred, 0, 1)
    
    # Compute Dice coefficient
    intersection = torch.sum(pred * target, dim=(0, 2, 3))
    pred_sum = torch.sum(pred, dim=(0, 2, 3))
    target_sum = torch.sum(target, dim=(0, 2, 3))
    
    dice_coeff = (2.0 * intersection + smooth) / (pred_sum + target_sum + smooth)
    
    # Return loss (1 - Dice)
    return (1 - dice_coeff).mean()


def bce_loss(pred, target, pos_weight=None):
    """
    Binary Cross Entropy Loss with optional positive weight for class imbalance.
    
    Args:
        pred: Predicted logits (B, C, H, W)
        target: Target binary masks (B, C, H, W)
        pos_weight: Weight for positive class (for imbalanced data)
    
    Returns:
        Scalar loss value
    """
    if pos_weight is not None:
        return F.binary_cross_entropy_with_logits(
            pred, target, pos_weight=torch.tensor(pos_weight, device=pred.device)
        )
    else:
        return F.binary_cross_entropy_with_logits(pred, target)


def combined_loss(pred, target, dice_weight=0.5, bce_weight=0.5, pos_weight=None, smooth=1e-5):
    """
    Combined BCE + Dice Loss (recommended for production).
    Provides both pixel-level accuracy (BCE) and region-level metrics (Dice).
    
    Args:
        pred: Predicted logits (B, C, H, W)
        target: Target binary masks (B, C, H, W)
        dice_weight: Weight for Dice component
        bce_weight: Weight for BCE component
        pos_weight: Weight for positive class in BCE
        smooth: Smoothing constant for Dice
    
    Returns:
        Scalar loss value
    """
    # BCE component
    bce = F.binary_cross_entropy_with_logits(pred, target)
    
    # Dice component
    pred_sigmoid = torch.sigmoid(pred)
    intersection = torch.sum(pred_sigmoid * target, dim=(0, 2, 3))
    pred_sum = torch.sum(pred_sigmoid, dim=(0, 2, 3))
    target_sum = torch.sum(target, dim=(0, 2, 3))
    dice_coeff = (2.0 * intersection + smooth) / (pred_sum + target_sum + smooth)
    dice = (1 - dice_coeff).mean()
    
    # Combined loss
    total_loss = bce_weight * bce + dice_weight * dice
    
    return total_loss


def focal_loss(pred, target, alpha=0.25, gamma=2.0):
    """
    Focal Loss for addressing class imbalance.
    
    Args:
        pred: Predicted logits (B, C, H, W)
        target: Target binary masks (B, C, H, W)
        alpha: Weighting factor in [0, 1]
        gamma: Exponent of the modulating factor
    
    Returns:
        Scalar loss value
    """
    # Binary cross entropy
    bce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
    
    # Focal term
    pred_probs = torch.sigmoid(pred)
    p_t = torch.where(target == 1, pred_probs, 1 - pred_probs)
    focal_weight = alpha * ((1 - p_t) ** gamma)
    
    # Focal loss
    focal = focal_weight * bce
    
    return focal.mean()


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def get_loss_fn(loss_type='combined', pos_weight=None, dice_weight=0.5, bce_weight=0.5):
    """
    Get loss function based on configuration.
    
    Args:
        loss_type: Type of loss ("combined", "dice", "bce", "focal")
        pos_weight: Positive class weight
        dice_weight: Weight for Dice in combined loss
        bce_weight: Weight for BCE in combined loss
    
    Returns:
        Loss function callable
    """
    if loss_type == 'combined':
        return lambda pred, target: combined_loss(
            pred, target, dice_weight=dice_weight, bce_weight=bce_weight,
            pos_weight=pos_weight
        )
    elif loss_type == 'dice':
        return dice_loss
    elif loss_type == 'bce':
        return lambda pred, target: bce_loss(pred, target, pos_weight=pos_weight)
    elif loss_type == 'focal':
        return focal_loss
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
