"""
Visualization and plotting utilities for training analysis.
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np


class TrainingVisualizer:
    """Visualize training metrics and results"""
    
    def __init__(self, output_dir='./plots'):
        """
        Initialize visualizer.
        
        Args:
            output_dir: Directory to save plots
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def plot_training_curves(self, history, save_path=None):
        """
        Plot training and validation curves.
        
        Args:
            history: Dictionary with training history
            save_path: Path to save figure (optional)
        """
        fig = plt.figure(figsize=(15, 10))
        gs = gridspec.GridSpec(2, 3, figure=fig)
        
        # Loss curves
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.plot(history['train_loss'], label='Train Loss', linewidth=2)
        ax1.plot(history['val_loss'], label='Val Loss', linewidth=2)
        ax1.set_xlabel('Epoch', fontsize=11)
        ax1.set_ylabel('Loss', fontsize=11)
        ax1.set_title('Training & Validation Loss', fontsize=12, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Dice curves
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.plot(history['train_dice'], label='Train Dice', linewidth=2)
        ax2.plot(history['val_dice'], label='Val Dice', linewidth=2)
        ax2.set_xlabel('Epoch', fontsize=11)
        ax2.set_ylabel('Dice', fontsize=11)
        ax2.set_title('Training & Validation Dice', fontsize=12, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # IoU curves
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.plot(history['train_iou'], label='Train IoU', linewidth=2)
        ax3.plot(history['val_iou'], label='Val IoU', linewidth=2)
        ax3.set_xlabel('Epoch', fontsize=11)
        ax3.set_ylabel('IoU', fontsize=11)
        ax3.set_title('Training & Validation IoU', fontsize=12, fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Learning rate
        ax4 = fig.add_subplot(gs[1, 0])
        ax4.semilogy(history['lr'], linewidth=2, color='orange')
        ax4.set_xlabel('Epoch', fontsize=11)
        ax4.set_ylabel('Learning Rate (log scale)', fontsize=11)
        ax4.set_title('Learning Rate Schedule', fontsize=12, fontweight='bold')
        ax4.grid(True, alpha=0.3)
        
        # F1 Score
        ax5 = fig.add_subplot(gs[1, 1])
        ax5.plot(history['val_f1'], label='Val F1', linewidth=2, color='purple')
        ax5.set_xlabel('Epoch', fontsize=11)
        ax5.set_ylabel('F1 Score', fontsize=11)
        ax5.set_title('Validation F1 Score', fontsize=12, fontweight='bold')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # Summary metrics
        ax6 = fig.add_subplot(gs[1, 2])
        ax6.axis('off')
        
        # Calculate summary metrics
        best_epoch_dice = np.argmax(history['val_dice'])
        best_epoch_iou = np.argmax(history['val_iou'])
        best_epoch_f1 = np.argmax(history['val_f1'])
        
        summary_text = f"""
TRAINING SUMMARY
        
Best Dice: {max(history['val_dice']):.4f} (Epoch {best_epoch_dice+1})
Best IoU: {max(history['val_iou']):.4f} (Epoch {best_epoch_iou+1})
Best F1: {max(history['val_f1']):.4f} (Epoch {best_epoch_f1+1})

Final Validation Loss: {history['val_loss'][-1]:.4f}
Final Learning Rate: {history['lr'][-1]:.6f}

Total Epochs: {len(history['train_loss'])}
        """
        
        ax6.text(0.1, 0.5, summary_text, fontsize=11, family='monospace',
                verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        
        # Save
        if save_path is None:
            save_path = self.output_dir / 'training_curves.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
        
        return fig
    
    def plot_metric_comparison(self, history, save_path=None):
        """
        Plot train vs validation metrics comparison.
        
        Args:
            history: Dictionary with training history
            save_path: Path to save figure (optional)
        """
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        epochs = np.arange(len(history['train_loss'])) + 1
        
        # Dice comparison
        axes[0, 0].bar(epochs - 0.2, history['train_dice'], width=0.4, label='Train', alpha=0.8)
        axes[0, 0].bar(epochs + 0.2, history['val_dice'], width=0.4, label='Val', alpha=0.8)
        axes[0, 0].set_xlabel('Epoch', fontsize=11)
        axes[0, 0].set_ylabel('Dice', fontsize=11)
        axes[0, 0].set_title('Dice Coefficient Comparison', fontsize=12, fontweight='bold')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3, axis='y')
        
        # IoU comparison
        axes[0, 1].bar(epochs - 0.2, history['train_iou'], width=0.4, label='Train', alpha=0.8)
        axes[0, 1].bar(epochs + 0.2, history['val_iou'], width=0.4, label='Val', alpha=0.8)
        axes[0, 1].set_xlabel('Epoch', fontsize=11)
        axes[0, 1].set_ylabel('IoU', fontsize=11)
        axes[0, 1].set_title('IoU Comparison', fontsize=12, fontweight='bold')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3, axis='y')
        
        # Loss convergence
        axes[1, 0].plot(epochs, history['train_loss'], marker='o', label='Train Loss', linewidth=2)
        axes[1, 0].plot(epochs, history['val_loss'], marker='s', label='Val Loss', linewidth=2)
        axes[1, 0].set_xlabel('Epoch', fontsize=11)
        axes[1, 0].set_ylabel('Loss', fontsize=11)
        axes[1, 0].set_title('Loss Convergence', fontsize=12, fontweight='bold')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Metric trends
        axes[1, 1].plot(epochs, history['val_dice'], marker='o', label='Dice', linewidth=2)
        axes[1, 1].plot(epochs, history['val_iou'], marker='s', label='IoU', linewidth=2)
        axes[1, 1].plot(epochs, history['val_f1'], marker='^', label='F1', linewidth=2)
        axes[1, 1].set_xlabel('Epoch', fontsize=11)
        axes[1, 1].set_ylabel('Score', fontsize=11)
        axes[1, 1].set_title('Validation Metrics Trends', fontsize=12, fontweight='bold')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save
        if save_path is None:
            save_path = self.output_dir / 'metric_comparison.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
        
        return fig
    
    def load_and_plot(self, history_file, output_dir=None):
        """
        Load history JSON and create plots.
        
        Args:
            history_file: Path to history JSON file
            output_dir: Directory to save plots
        """
        # Load history
        with open(history_file, 'r') as f:
            history = json.load(f)
        
        if output_dir:
            self.output_dir = Path(output_dir)
            self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create plots
        self.plot_training_curves(history)
        self.plot_metric_comparison(history)
        
        plt.close('all')
    
    @staticmethod
    def plot_predictions(image, mask, overlay, save_path=None):
        """
        Plot original image, mask, and overlay.
        
        Args:
            image: Original image
            mask: Segmentation mask
            overlay: Overlay visualization
            save_path: Path to save figure (optional)
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axes[0].imshow(image)
        axes[0].set_title('Original Image', fontsize=12, fontweight='bold')
        axes[0].axis('off')
        
        # Mask
        axes[1].imshow(mask, cmap='gray')
        axes[1].set_title('Segmentation Mask', fontsize=12, fontweight='bold')
        axes[1].axis('off')
        
        # Overlay
        axes[2].imshow(overlay)
        axes[2].set_title('Overlay', fontsize=12, fontweight='bold')
        axes[2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Visualize training results')
    parser.add_argument('--history', type=str, required=True, help='Path to history JSON file')
    parser.add_argument('--output_dir', type=str, default='./plots', help='Output directory')
    
    args = parser.parse_args()
    
    visualizer = TrainingVisualizer(output_dir=args.output_dir)
    visualizer.load_and_plot(args.history, output_dir=args.output_dir)
    print("Visualization complete!")
