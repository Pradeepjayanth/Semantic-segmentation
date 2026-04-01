"""
Production-level configuration for drivable area segmentation model.
All hyperparameters centralized here for easy tuning.
"""

import os
from pathlib import Path


class Config:
    """Configuration class for drivable area segmentation model."""
    
    # ============================================================================
    # PATHS
    # ============================================================================
    PROJECT_ROOT = Path(__file__).parent.absolute()
    DATA_DIR = PROJECT_ROOT / "data"
    TRAIN_IMG_DIR = DATA_DIR / "images" / "train"
    TRAIN_MASK_DIR = DATA_DIR / "masks" / "train"
    VAL_IMG_DIR = DATA_DIR / "images" / "val"
    VAL_MASK_DIR = DATA_DIR / "masks" / "val"
    TEST_IMG_DIR = DATA_DIR / "images" / "test"
    TEST_MASK_DIR = DATA_DIR / "masks" / "test"

    # Output directories
    CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
    LOG_DIR = PROJECT_ROOT / "logs"
    RUNS_DIR = PROJECT_ROOT / "runs"
    PREDICTIONS_DIR = PROJECT_ROOT / "predictions"
    PLOTS_DIR = PROJECT_ROOT / "plots"

    # Model paths
    BEST_MODEL_PATH = CHECKPOINT_DIR / "best_model.pth"
    LAST_MODEL_PATH = CHECKPOINT_DIR / "last_model.pth"

    # ============================================================================
    # MODEL ARCHITECTURE
    # ============================================================================
    INPUT_CHANNELS = 3
    OUTPUT_CHANNELS = 1  # Binary segmentation: drivable vs non-drivable
    BASE_FEATURES = 64  # Starting feature channels
    USE_DROPOUT = True
    DROPOUT_RATE = 0.3  # Dropout probability
    UNET_DEPTH = 5  # Number of encoder/decoder levels
    
    # Alias for compatibility
    IMG_SIZE = 256

    # ============================================================================
    # DATA LOADING
    # ============================================================================
    IMAGE_SIZE = 256
    BATCH_SIZE = 16
    NUM_WORKERS = 4
    VAL_SPLIT = 0.2  # Validation split ratio
    PIN_MEMORY = True  # Faster data loading on GPU

    # ============================================================================
    # TRAINING HYPERPARAMETERS
    # ============================================================================
    EPOCHS = 30
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-5
    GRADIENT_CLIP = 1.0  # Gradient clipping value
    WARMUP_EPOCHS = 5  # Learning rate warmup

    # Optimizer
    OPTIMIZER = "adam"  # "adam" or "sgd"
    BETA1 = 0.9
    BETA2 = 0.999

    # Loss function configuration
    LOSS_TYPE = "combined"  # "combined" (BCE+Dice), "dice", "bce", "focal"
    DICE_WEIGHT = 0.5  # Weight for Dice in combined loss
    BCE_WEIGHT = 0.5  # Weight for BCE in combined loss

    # Class imbalance handling
    USE_POS_WEIGHT = True
    POS_WEIGHT = 3.0  # Positive class weight (increase if drivable area is rare)
    DICE_SMOOTH = 1e-5

    # ============================================================================
    # VALIDATION & EARLY STOPPING
    # ============================================================================
    EARLY_STOPPING = True
    EARLY_STOPPING_PATIENCE = 15  # Epochs to wait for improvement
    EARLY_STOPPING_METRIC = "iou"  # "iou", "dice", or "loss"
    EARLY_STOPPING_MODE = "max"  # "max" for metrics, "min" for loss

    # Learning rate scheduling
    SCHEDULER = "reduce_on_plateau"  # "reduce_on_plateau", "cosine", "linear"
    LR_SCHEDULER_FACTOR = 0.5  # Reduction factor
    LR_SCHEDULER_PATIENCE = 5  # Patience before reducing
    LR_SCHEDULER_COOLDOWN = 2

    # ============================================================================
    # INFERENCE
    # ============================================================================
    DEVICE = "cuda"  # "cuda" or "cpu"
    INFERENCE_BATCH_SIZE = 32
    INFERENCE_DEVICE = "cuda"  # Device for inference
    MORPH_KERNEL_SIZE = 5  # Morphological kernel size for post-processing
    APPLY_MORPHOLOGICAL_OPS = True  # Smooth masks
    CONFIDENCE_THRESHOLD = 0.3  # Prediction threshold

    # ============================================================================
    # LOGGING & MONITORING
    # ============================================================================
    LOG_LEVEL = "INFO"
    SAVE_CHECKPOINT_FREQ = 5  # Save checkpoint every N epochs
    EVAL_FREQ = 1  # Evaluate every N epochs
    PRINT_FREQ = 10  # Print metrics every N batches
    USE_TENSORBOARD = False
    USE_LOGGING = True  # Use logging module instead of prints

    # ============================================================================
    # AUGMENTATION
    # ============================================================================
    USE_AUGMENTATION = True
    AUG_HFLIP_PROB = 0.5
    AUG_VFLIP_PROB = 0.3
    AUG_ROTATION_PROB = 0.5
    AUG_ROTATION_DEGREES = 15
    AUG_BRIGHTNESS = 0.2
    AUG_CONTRAST = 0.2

    # ============================================================================
    # PERFORMANCE OPTIONS
    # ============================================================================
    MIXED_PRECISION = False  # Use automatic mixed precision training
    CUDNN_BENCHMARK = True  # Enable CUDNN benchmark for faster training
    NUM_ACCUMULATION_STEPS = 1  # Gradient accumulation steps
    AMP_OPT_LEVEL = "O1"  # Apex AMP optimization level

    # ============================================================================
    # INFERENCE OPTIONS
    # ============================================================================
    VIDEO_FPS = 30
    VIDEO_CODEC = "mp4v"
    WEBCAM_DEVICE = 0
    SHOW_FPS = True
    SHOW_OVERLAY = True  # Overlay prediction on input image

    # ============================================================================
    # RANDOM SEED (for reproducibility)
    # ============================================================================
    SEED = 42
    
    @classmethod
    def create_directories(cls):
        """Create all necessary directories if they don't exist."""
        for d in [cls.CHECKPOINT_DIR, cls.LOG_DIR, cls.RUNS_DIR, 
                  cls.PREDICTIONS_DIR, cls.PLOTS_DIR]:
            d.mkdir(parents=True, exist_ok=True)


# Create directories on import
Config.create_directories()


# ============================================================================
# Module-level exports for backward compatibility
# Allows accessing config attributes both ways:
# - config.INPUT_CHANNELS (module level)
# - Config.INPUT_CHANNELS (class level)
# ============================================================================

# PATHS
PROJECT_ROOT = Config.PROJECT_ROOT
DATA_DIR = Config.DATA_DIR
TRAIN_IMG_DIR = Config.TRAIN_IMG_DIR
TRAIN_MASK_DIR = Config.TRAIN_MASK_DIR
VAL_IMG_DIR = Config.VAL_IMG_DIR
VAL_MASK_DIR = Config.VAL_MASK_DIR
TEST_IMG_DIR = Config.TEST_IMG_DIR
TEST_MASK_DIR = Config.TEST_MASK_DIR
CHECKPOINT_DIR = Config.CHECKPOINT_DIR
LOG_DIR = Config.LOG_DIR
RUNS_DIR = Config.RUNS_DIR
PREDICTIONS_DIR = Config.PREDICTIONS_DIR
PLOTS_DIR = Config.PLOTS_DIR
BEST_MODEL_PATH = Config.BEST_MODEL_PATH
LAST_MODEL_PATH = Config.LAST_MODEL_PATH

# MODEL ARCHITECTURE
INPUT_CHANNELS = Config.INPUT_CHANNELS
OUTPUT_CHANNELS = Config.OUTPUT_CHANNELS
BASE_FEATURES = Config.BASE_FEATURES
USE_DROPOUT = Config.USE_DROPOUT
DROPOUT_RATE = Config.DROPOUT_RATE
UNET_DEPTH = Config.UNET_DEPTH
IMG_SIZE = Config.IMG_SIZE

# DATA LOADING
IMAGE_SIZE = Config.IMAGE_SIZE
BATCH_SIZE = Config.BATCH_SIZE
NUM_WORKERS = Config.NUM_WORKERS
VAL_SPLIT = Config.VAL_SPLIT
PIN_MEMORY = Config.PIN_MEMORY

# TRAINING HYPERPARAMETERS
EPOCHS = Config.EPOCHS
LEARNING_RATE = Config.LEARNING_RATE
WEIGHT_DECAY = Config.WEIGHT_DECAY
GRADIENT_CLIP = Config.GRADIENT_CLIP
WARMUP_EPOCHS = Config.WARMUP_EPOCHS
OPTIMIZER = Config.OPTIMIZER
BETA1 = Config.BETA1
BETA2 = Config.BETA2
LOSS_TYPE = Config.LOSS_TYPE
DICE_WEIGHT = Config.DICE_WEIGHT
BCE_WEIGHT = Config.BCE_WEIGHT
USE_POS_WEIGHT = Config.USE_POS_WEIGHT
POS_WEIGHT = Config.POS_WEIGHT
DICE_SMOOTH = Config.DICE_SMOOTH

# VALIDATION & EARLY STOPPING
EARLY_STOPPING = Config.EARLY_STOPPING
EARLY_STOPPING_PATIENCE = Config.EARLY_STOPPING_PATIENCE
EARLY_STOPPING_METRIC = Config.EARLY_STOPPING_METRIC
EARLY_STOPPING_MODE = Config.EARLY_STOPPING_MODE
SCHEDULER = Config.SCHEDULER
LR_SCHEDULER_FACTOR = Config.LR_SCHEDULER_FACTOR
LR_SCHEDULER_PATIENCE = Config.LR_SCHEDULER_PATIENCE
LR_SCHEDULER_COOLDOWN = Config.LR_SCHEDULER_COOLDOWN

# INFERENCE
DEVICE = Config.DEVICE
INFERENCE_BATCH_SIZE = Config.INFERENCE_BATCH_SIZE
INFERENCE_DEVICE = Config.INFERENCE_DEVICE
MORPH_KERNEL_SIZE = Config.MORPH_KERNEL_SIZE
APPLY_MORPHOLOGICAL_OPS = Config.APPLY_MORPHOLOGICAL_OPS
CONFIDENCE_THRESHOLD = Config.CONFIDENCE_THRESHOLD

# LOGGING & MONITORING
LOG_LEVEL = Config.LOG_LEVEL
SAVE_CHECKPOINT_FREQ = Config.SAVE_CHECKPOINT_FREQ
EVAL_FREQ = Config.EVAL_FREQ
PRINT_FREQ = Config.PRINT_FREQ
USE_TENSORBOARD = Config.USE_TENSORBOARD
USE_LOGGING = Config.USE_LOGGING

# AUGMENTATION
USE_AUGMENTATION = Config.USE_AUGMENTATION
AUG_HFLIP_PROB = Config.AUG_HFLIP_PROB
AUG_VFLIP_PROB = Config.AUG_VFLIP_PROB
AUG_ROTATION_PROB = Config.AUG_ROTATION_PROB
AUG_ROTATION_DEGREES = Config.AUG_ROTATION_DEGREES
AUG_BRIGHTNESS = Config.AUG_BRIGHTNESS
AUG_CONTRAST = Config.AUG_CONTRAST

# PERFORMANCE OPTIONS
MIXED_PRECISION = Config.MIXED_PRECISION
CUDNN_BENCHMARK = Config.CUDNN_BENCHMARK
NUM_ACCUMULATION_STEPS = Config.NUM_ACCUMULATION_STEPS
AMP_OPT_LEVEL = Config.AMP_OPT_LEVEL

# INFERENCE OPTIONS
VIDEO_FPS = Config.VIDEO_FPS
VIDEO_CODEC = Config.VIDEO_CODEC
WEBCAM_DEVICE = Config.WEBCAM_DEVICE
SHOW_FPS = Config.SHOW_FPS
SHOW_OVERLAY = Config.SHOW_OVERLAY

# RANDOM SEED
SEED = Config.SEED
