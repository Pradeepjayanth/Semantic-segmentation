"""
Production-grade training script for drivable area segmentation model.
Features: Early stopping, learning rate scheduling, logging, checkpointing.
"""

import os
import sys
import logging
import json
from pathlib import Path
from datetime import datetime
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import config
from models.unet import UNet, count_parameters
from utils.dataset import get_data_loaders
from utils.metrics import (
    DiceCoefficient, IoU, F1Score, 
    get_loss_fn, combined_loss
)


# ============================================================================
# LOGGING SETUP
# ============================================================================

def setup_logging(log_dir):
    """Setup logging configuration"""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    log_file = log_dir / f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    logging.basicConfig(
        level=getattr(logging, config.LOG_LEVEL),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    logger = logging.getLogger('training')
    return logger, log_file


logger = None


# ============================================================================
# EARLY STOPPING
# ============================================================================

class EarlyStopping:
    """Early stopping to prevent overfitting"""
    
    def __init__(self, patience=15, metric_name='iou', mode='max', delta=1e-4):
        """
        Args:
            patience: Number of epochs to wait for improvement
            metric_name: Metric to monitor
            mode: 'max' for maximization, 'min' for minimization
            delta: Minimum change to qualify as improvement
        """
        self.patience = patience
        self.metric_name = metric_name
        self.mode = mode
        self.delta = delta
        self.counter = 0
        self.best_metric = None
        self.early_stop = False
    
    def __call__(self, metric_value, model, optimizer, epoch, save_path):
        """
        Check if training should stop.
        
        Args:
            metric_value: Current metric value
            model: Model to save
            optimizer: Optimizer state
            epoch: Current epoch
            save_path: Path to save best model
        """
        if self.best_metric is None:
            self.best_metric = metric_value
            self._save_checkpoint(model, optimizer, epoch, save_path)
        elif (self.mode == 'max' and metric_value > self.best_metric + self.delta) or \
             (self.mode == 'min' and metric_value < self.best_metric - self.delta):
            self.best_metric = metric_value
            self.counter = 0
            self._save_checkpoint(model, optimizer, epoch, save_path)
            logger.info(f"✓ New best model with {self.metric_name}={metric_value:.4f}")
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                logger.warning(f"Early stopping triggered! No improvement for {self.patience} epochs.")
    
    def _save_checkpoint(self, model, optimizer, epoch, save_path):
        """Save checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state': model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'metric': self.best_metric,
        }
        torch.save(checkpoint, save_path)


# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================

def train_epoch(model, train_loader, optimizer, loss_fn, device, epoch, total_epochs):
    """
    Train for one epoch.
    
    Args:
        model: Model to train
        train_loader: Training data loader
        optimizer: Optimizer
        loss_fn: Loss function
        device: Device to train on
        epoch: Current epoch
        total_epochs: Total epochs
    
    Returns:
        Average loss and metrics for the epoch
    """
    model.train()
    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    num_batches = 0
    
    pbar = tqdm(
        train_loader, 
        desc=f'Epoch {epoch+1}/{total_epochs} [TRAIN]',
        leave=True
    )
    
    for batch_idx, (images, masks) in enumerate(pbar):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_fn(outputs, masks)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        if config.GRADIENT_CLIP > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRADIENT_CLIP)
        
        optimizer.step()
        
        # Compute metrics
        with torch.no_grad():
            pred_sigmoid = torch.sigmoid(outputs)
            dice = DiceCoefficient.compute(pred_sigmoid, masks)
            iou = IoU.compute(pred_sigmoid, masks)
        
        total_loss += loss.item()
        total_dice += dice
        total_iou += iou
        num_batches += 1
        
        # Update progress bar
        if (batch_idx + 1) % config.PRINT_FREQ == 0:
            avg_loss = total_loss / num_batches
            avg_dice = total_dice / num_batches
            avg_iou = total_iou / num_batches
            pbar.set_postfix({
                'loss': f'{avg_loss:.4f}',
                'dice': f'{avg_dice:.4f}',
                'iou': f'{avg_iou:.4f}'
            })
    
    return (total_loss / num_batches, 
            total_dice / num_batches, 
            total_iou / num_batches)


def validate(model, val_loader, loss_fn, device, epoch, total_epochs):
    """
    Validate model.
    
    Args:
        model: Model to validate
        val_loader: Validation data loader
        loss_fn: Loss function
        device: Device to validate on
        epoch: Current epoch
        total_epochs: Total epochs
    
    Returns:
        Average loss and metrics
    """
    model.eval()
    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    total_f1 = 0.0
    num_batches = 0
    
    with torch.no_grad():
        pbar = tqdm(
            val_loader,
            desc=f'Epoch {epoch+1}/{total_epochs} [VAL]',
            leave=True
        )
        
        for images, masks in pbar:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            
            # Forward pass
            outputs = model(images)
            loss = loss_fn(outputs, masks)
            
            # Compute metrics
            pred_sigmoid = torch.sigmoid(outputs)
            dice = DiceCoefficient.compute(pred_sigmoid, masks)
            iou = IoU.compute(pred_sigmoid, masks)
            f1 = F1Score.compute(pred_sigmoid, masks)
            
            total_loss += loss.item()
            total_dice += dice
            total_iou += iou
            total_f1 += f1
            num_batches += 1
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'dice': f'{dice:.4f}',
                'iou': f'{iou:.4f}',
                'f1': f'{f1:.4f}'
            })
    
    return (total_loss / num_batches,
            total_dice / num_batches,
            total_iou / num_batches,
            total_f1 / num_batches)


# ============================================================================
# MAIN TRAINING LOOP
# ============================================================================

def train():
    """Main training function"""
    global logger
    
    # Setup logging
    logger, log_file = setup_logging(config.LOG_DIR)
    logger.info("=" * 80)
    logger.info("DRIVABLE AREA SEGMENTATION - TRAINING STARTED")
    logger.info("=" * 80)
    
    # Device setup
    if torch.cuda.is_available() and config.DEVICE == "cuda":
        device = torch.device("cuda")
        logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        if config.CUDNN_BENCHMARK:
            torch.backends.cudnn.benchmark = True
            logger.info("CUDNN Benchmark enabled")
    else:
        device = torch.device("cpu")
        logger.info("Using CPU")
    
    # Set random seed for reproducibility
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(config.SEED)
    
    # Model
    logger.info(f"\nInitializing model: UNet (depth={config.UNET_DEPTH}, base_features={config.BASE_FEATURES})")
    model = UNet(
        in_channels=config.INPUT_CHANNELS,
        out_channels=config.OUTPUT_CHANNELS,
        base_features=config.BASE_FEATURES,
        depth=config.UNET_DEPTH,
        dropout_rate=config.DROPOUT_RATE if config.USE_DROPOUT else 0.0,
        use_dropout=config.USE_DROPOUT
    ).to(device)
    
    total_params = count_parameters(model)
    logger.info(f"Total parameters: {total_params:,} ({total_params * 4 / (1024*1024):.2f} MB)")
    
    # Loss function
    logger.info(f"\nLoss function: {config.LOSS_TYPE}")
    loss_fn = get_loss_fn(
        loss_type=config.LOSS_TYPE,
        pos_weight=config.POS_WEIGHT if config.USE_POS_WEIGHT else None,
        dice_weight=config.DICE_WEIGHT,
        bce_weight=config.BCE_WEIGHT
    )
    
    # Optimizer
    if config.OPTIMIZER == "adam":
        optimizer = optim.Adam(
            model.parameters(),
            lr=config.LEARNING_RATE,
            betas=(config.BETA1, config.BETA2),
            weight_decay=config.WEIGHT_DECAY
        )
        logger.info(f"Optimizer: Adam (lr={config.LEARNING_RATE}, weight_decay={config.WEIGHT_DECAY})")
    else:
        optimizer = optim.SGD(
            model.parameters(),
            lr=config.LEARNING_RATE,
            momentum=0.9,
            weight_decay=config.WEIGHT_DECAY
        )
        logger.info(f"Optimizer: SGD (lr={config.LEARNING_RATE}, momentum=0.9)")
    
    # Learning rate scheduler
    if config.SCHEDULER == "reduce_on_plateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='max' if config.EARLY_STOPPING_MODE == 'max' else 'min',
            factor=config.LR_SCHEDULER_FACTOR,
            patience=config.LR_SCHEDULER_PATIENCE,
            cooldown=config.LR_SCHEDULER_COOLDOWN,
            verbose=True
        )
        logger.info(f"Scheduler: ReduceLROnPlateau (factor={config.LR_SCHEDULER_FACTOR})")
    elif config.SCHEDULER == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.EPOCHS, eta_min=1e-6
        )
        logger.info("Scheduler: CosineAnnealing")
    else:
        scheduler = None
        logger.info("Scheduler: None")
    
    # Data loaders
    logger.info(f"\nLoading data from {config.TRAIN_IMG_DIR}")
    train_loader, val_loader = get_data_loaders(
        config.TRAIN_IMG_DIR, config.TRAIN_MASK_DIR,
        config.VAL_IMG_DIR, config.VAL_MASK_DIR,
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS,
        image_size=config.IMAGE_SIZE
    )
    
    if train_loader is None:
        logger.error("Failed to load data. Please check data paths.")
        return
    
    logger.info(f"Training samples: {len(train_loader.dataset)}")
    logger.info(f"Validation samples: {len(val_loader.dataset)}")
    
    # TensorBoard
    if config.USE_TENSORBOARD:
        writer = SummaryWriter(str(config.RUNS_DIR / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"))
        logger.info(f"TensorBoard: {config.RUNS_DIR}")
    else:
        writer = None
    
    # Early stopping
    early_stopping = EarlyStopping(
        patience=config.EARLY_STOPPING_PATIENCE,
        metric_name=config.EARLY_STOPPING_METRIC,
        mode=config.EARLY_STOPPING_MODE
    ) if config.EARLY_STOPPING else None
    
    # Training history
    history = {
        'train_loss': [], 'train_dice': [], 'train_iou': [],
        'val_loss': [], 'val_dice': [], 'val_iou': [], 'val_f1': [],
        'lr': []
    }
    
    logger.info("\n" + "=" * 80)
    logger.info("STARTING TRAINING")
    logger.info("=" * 80)
    
    # Training loop
    for epoch in range(config.EPOCHS):
        logger.info(f"\nEpoch {epoch + 1}/{config.EPOCHS}")
        
        # Train
        train_loss, train_dice, train_iou = train_epoch(
            model, train_loader, optimizer, loss_fn, device, epoch, config.EPOCHS
        )
        
        # Validate
        val_loss, val_dice, val_iou, val_f1 = validate(
            model, val_loader, loss_fn, device, epoch, config.EPOCHS
        )
        
        # Store history
        history['train_loss'].append(train_loss)
        history['train_dice'].append(train_dice)
        history['train_iou'].append(train_iou)
        history['val_loss'].append(val_loss)
        history['val_dice'].append(val_dice)
        history['val_iou'].append(val_iou)
        history['val_f1'].append(val_f1)
        history['lr'].append(optimizer.param_groups[0]['lr'])
        
        # Log to TensorBoard
        if writer:
            writer.add_scalar('Loss/train', train_loss, epoch)
            writer.add_scalar('Loss/val', val_loss, epoch)
            writer.add_scalar('Dice/train', train_dice, epoch)
            writer.add_scalar('Dice/val', val_dice, epoch)
            writer.add_scalar('IoU/train', train_iou, epoch)
            writer.add_scalar('IoU/val', val_iou, epoch)
            writer.add_scalar('F1/val', val_f1, epoch)
            writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)
        
        # Print metrics
        logger.info(f"Train Loss: {train_loss:.4f} | Dice: {train_dice:.4f} | IoU: {train_iou:.4f}")
        logger.info(f"Val Loss: {val_loss:.4f} | Dice: {val_dice:.4f} | IoU: {val_iou:.4f} | F1: {val_f1:.4f}")
        
        # Save last model
        if (epoch + 1) % config.SAVE_CHECKPOINT_FREQ == 0:
            torch.save(model.state_dict(), config.LAST_MODEL_PATH)
        
        # Learning rate scheduling
        if scheduler:
            if config.SCHEDULER == "reduce_on_plateau":
                metric_val = val_iou if config.EARLY_STOPPING_METRIC == 'iou' else val_loss
                scheduler.step(metric_val)
            else:
                scheduler.step()
        
        # Early stopping
        if config.EARLY_STOPPING:
            metric_val = val_iou if config.EARLY_STOPPING_METRIC == 'iou' else val_loss
            early_stopping(metric_val, model, optimizer, epoch, config.BEST_MODEL_PATH)
            
            if early_stopping.early_stop:
                logger.info(f"\nEarly stopping triggered after {epoch + 1} epochs")
                break
    
    # Save final history
    history_file = config.LOG_DIR / f"history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(history_file, 'w') as f:
        json.dump(history, f, indent=2)
    logger.info(f"\nTraining history saved to {history_file}")
    
    # Cleanup
    if writer:
        writer.close()
    
    logger.info("\n" + "=" * 80)
    logger.info("TRAINING COMPLETED!")
    logger.info("=" * 80)
    logger.info(f"Best model saved to: {config.BEST_MODEL_PATH}")
    logger.info(f"Log file: {log_file}")


if __name__ == "__main__":
    train()
