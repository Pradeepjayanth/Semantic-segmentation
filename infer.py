"""
Production-grade inference script for drivable area segmentation.
Features: Image, video, and webcam support with FPS calculation and overlay.
"""

import os
import sys
import time
import logging
import cv2
import numpy as np
import torch
import argparse
from pathlib import Path
from collections import deque

import config
from models.unet import UNet


# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class SegmentationInference:
    """High-performance inference engine for segmentation"""
    
    def __init__(self, model_path, device='cuda', image_size=256):
        """
        Initialize inference engine.
        
        Args:
            model_path: Path to saved model weights
            device: 'cuda' or 'cpu'
            image_size: Input image size
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.image_size = image_size
        
        logger.info(f"Using device: {self.device}")
        
        # Load model
        self.model = UNet(
            in_channels=config.INPUT_CHANNELS,
            out_channels=config.OUTPUT_CHANNELS,
            base_features=config.BASE_FEATURES,
            depth=config.UNET_DEPTH,
            dropout_rate=0.0,  # No dropout during inference
            use_dropout=False
        ).to(self.device)
        
        # Load weights
        if not os.path.exists(model_path):
            error_msg = f"Model checkpoint not found at: {model_path}. Make sure to train the model or download the pre-trained weights."
            logger.error(error_msg)
            raise FileNotFoundError(error_msg)
        
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
        except Exception as e:
            logger.error(f"Failed to load checkpoint file. Is it corrupted? Error: {e}")
            raise
        if isinstance(checkpoint, dict):
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            elif 'model_state' in checkpoint:
                state_dict = checkpoint['model_state']
            elif 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                state_dict = checkpoint
        else:
            state_dict = checkpoint
        
        # Log model architecture before loading
        logger.info(f"Model architecture: in_channels={self.model.in_channels}, "
                   f"out_channels={self.model.out_channels}, "
                   f"base_features={self.model.base_features}, "
                   f"depth={self.model.depth}")
        
        logger.info(f"State dict keys count: {len(state_dict)}")
        logger.info(f"Model state_dict keys count: {len(self.model.state_dict())}")
        
        # Validate key matching
        missing_keys = set(self.model.state_dict().keys()) - set(state_dict.keys())
        extra_keys = set(state_dict.keys()) - set(self.model.state_dict().keys())
        
        if missing_keys:
            logger.warning(f"Missing keys in checkpoint: {list(missing_keys)[:5]}...")
        if extra_keys:
            logger.warning(f"Extra keys in checkpoint: {list(extra_keys)[:5]}...")
        
        # Load state dict with missing_ok (for compatibility)
        try:
            self.model.load_state_dict(state_dict, strict=False)
            logger.info("Model loaded successfully (non-strict mode)")
        except Exception as load_error:
            logger.error(f"Failed to load state dict: {str(load_error)}")
            raise
        
        self.model.eval()
        logger.info(f"Model loaded from {model_path}")
        
        # FPS tracking
        self.fps_deque = deque(maxlen=30)  # Keep last 30 frame times
        self.last_time = time.time()
    
    def preprocess(self, image):
        """
        Preprocess image for model input with validation.
        
        Args:
            image: Input image (BGR from OpenCV)
        
        Returns:
            Preprocessed tensor (1, 3, H, W) and original BGR image
        """
        # Store original for overlay
        original = image.copy()
        
        # Validate input has 3 channels
        if len(image.shape) != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected BGR image with 3 channels, got shape: {image.shape}")
        
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize to exact model input size
        image_resized = cv2.resize(image_rgb, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        
        # Normalize to [0, 1]
        image_norm = image_resized.astype(np.float32) / 255.0
        
        # Convert to tensor (C, H, W) and add batch dimension
        image_tensor = torch.from_numpy(np.transpose(image_norm, (2, 0, 1)).copy())
        image_tensor = image_tensor.unsqueeze(0).to(self.device)
        
        return image_tensor, original, image_resized.shape[:2]
    
    def predict(self, image, get_confidence=False):
        """
        Run inference on image with comprehensive shape debugging.
        
        Args:
            image: Input image (BGR from OpenCV)
            get_confidence: Return confidence map
        
        Returns:
            Predicted mask (binary) and FPS
        """
        try:
            # Preprocess with validation
            input_tensor, original, resized_shape = self.preprocess(image)
            
            # Validate tensor before inference
            if input_tensor.shape != (1, 3, 256, 256):
                raise ValueError(f"Tensor shape mismatch: expected (1, 3, 256, 256), got {input_tensor.shape}")
            
            # Inference with gradient disabled
            with torch.no_grad():
                # Forward pass
                output = self.model(input_tensor)
                
                # CRITICAL: Apply sigmoid to get 0-1 probability range
                pred_sigmoid = torch.sigmoid(output)
        
            # Post-process
            # Ensure 2D output (H, W)
            pred_mask = pred_sigmoid.detach().cpu().numpy()[0, 0]
            
            # Resize back to original size
            pred_mask_original = cv2.resize(pred_mask, (original.shape[1], original.shape[0]))
            
            # Apply threshold (Ensure values are ONLY 0 or 255 for visualization)
            pred_binary = (pred_mask_original > config.CONFIDENCE_THRESHOLD).astype(np.uint8) * 255
            
            # Apply morphological operations for smoothing
            if config.APPLY_MORPHOLOGICAL_OPS:
                kernel = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE,
                    (config.MORPH_KERNEL_SIZE, config.MORPH_KERNEL_SIZE)
                )
                pred_binary = cv2.morphologyEx(pred_binary, cv2.MORPH_CLOSE, kernel)
                pred_binary = cv2.morphologyEx(pred_binary, cv2.MORPH_OPEN, kernel)
            
            # Track FPS
            current_time = time.time()
            fps = 1.0 / (current_time - self.last_time + 1e-6)
            self.fps_deque.append(fps)
            self.last_time = current_time
            avg_fps = np.mean(self.fps_deque)
            
            if get_confidence:
                return pred_binary, pred_mask_original, avg_fps
            else:
                return pred_binary, avg_fps
                
        except RuntimeError as e:
            logger.error(f"[ERROR] Model inference RuntimeError: {str(e)}")
            logger.error(f"[HINT] Check if model architecture matches saved checkpoint")
            raise
        except Exception as e:
            logger.error(f"[ERROR] Unexpected error during prediction: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
            raise
    
    def _create_overlay(self, image, mask, alpha=0.4):
        """
        Create overlay of mask on image.
        
        Args:
            image: Original image (BGR)
            mask: Segmentation mask (binary)
            alpha: Transparency alpha
        
        Returns:
            Overlayed image
        """
        # Create colored mask (green for drivable area)
        colored_mask = np.zeros_like(image)
        colored_mask[mask > 127] = [0, 255, 0]  # Green for drivable
        
        # Blend
        overlay = cv2.addWeighted(image, 1 - alpha, colored_mask, alpha, 0)
        
        return overlay
    
    def infer_image(self, image_path, output_dir=None, show_overlay=True):
        """
        Run inference on single image.
        
        Args:
            image_path: Path to input image
            output_dir: Directory to save output (optional)
            show_overlay: Show overlay visualization
        
        Returns:
            Predicted mask
        """
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        logger.info(f"Processing image: {image_path}")
        
        # Inference
        pred_mask, raw_prob_map, avg_fps = self.predict(image, get_confidence=True)
        
        # Create output
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            image_name = Path(image_path).stem
            
            # Save raw probability heatmap (User requirement)
            # raw_prob_map is between 0 and 1
            heatmap_uint8 = (raw_prob_map * 255).astype(np.uint8)
            heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
            heatmap_path = output_dir / f"{image_name}_heatmap.jpg"
            cv2.imwrite(str(heatmap_path), heatmap_colored)
            logger.info(f"Raw prediction heatmap saved to: {heatmap_path}")
            
            # Save mask
            mask_path = output_dir / f"{image_name}_mask.png"
            cv2.imwrite(str(mask_path), pred_mask)
            logger.info(f"Mask saved to: {mask_path}")
            
            # Save overlay
            if show_overlay:
                overlay = self._create_overlay(image, pred_mask)
                overlay_path = output_dir / f"{image_name}_overlay.jpg"
                cv2.imwrite(str(overlay_path), overlay)
                logger.info(f"Overlay saved to: {overlay_path}")
        
        logger.info(f"FPS: {avg_fps:.2f}")
        
        return pred_mask
    
    def infer_batch(self, image_dir, output_dir, show_overlay=True):
        """
        Run inference on batch of images.
        
        Args:
            image_dir: Directory with input images
            output_dir: Directory to save outputs
            show_overlay: Save overlay visualizations
        """
        image_dir = Path(image_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Get image files
        image_files = sorted([
            f for f in image_dir.iterdir()
            if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']
        ])
        
        logger.info(f"Found {len(image_files)} images in {image_dir}")
        
        fps_list = []
        for img_path in image_files:
            try:
                image = cv2.imread(str(img_path))
                pred_mask, avg_fps = self.predict(image)
                fps_list.append(avg_fps)
                
                # Save mask
                mask_path = output_dir / f"{img_path.stem}_mask.png"
                cv2.imwrite(str(mask_path), pred_mask)
                
                # Save overlay
                if show_overlay:
                    overlay = self._create_overlay(image, pred_mask)
                    overlay_path = output_dir / f"{img_path.stem}_overlay.jpg"
                    cv2.imwrite(str(overlay_path), overlay)
                
                logger.info(f"✓ {img_path.name} - FPS: {avg_fps:.2f}")
            
            except Exception as e:
                logger.error(f"✗ Error processing {img_path.name}: {e}")
        
        if fps_list:
            avg_fps = np.mean(fps_list)
            logger.info(f"\nBatch processing completed. Average FPS: {avg_fps:.2f}")
    
    def infer_video(self, video_path, output_dir=None, show_video=True):
        """
        Run inference on video file.
        
        Args:
            video_path: Path to input video
            output_dir: Directory to save output video (optional)
            show_video: Display video during processing
        """
        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Video not found: {video_path}")
        
        # Get video properties
        fps_video = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        logger.info(f"Video: {video_path}")
        logger.info(f"Resolution: {width}x{height}, FPS: {fps_video}, Frames: {total_frames}")
        
        # Setup output video writer if needed
        out_writer = None
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / f"output_{Path(video_path).stem}.mp4"
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out_writer = cv2.VideoWriter(str(output_path), fourcc, fps_video, (width, height))
            logger.info(f"Output video will be saved to: {output_path}")
        
        framecnt = 0
        fps_list = []
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Inference
                pred_mask, avg_fps = self.predict(frame)
                fps_list.append(avg_fps)
                
                # Create overlay
                overlay = self._create_overlay(frame, pred_mask, alpha=0.5)
                
                # Add FPS text
                if config.SHOW_FPS:
                    cv2.putText(
                        overlay,
                        f"FPS: {avg_fps:.1f}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0,
                        (0, 255, 0),
                        2
                    )
                
                # Write to output video
                if out_writer:
                    out_writer.write(overlay)
                
                # Display
                if show_video:
                    cv2.imshow('Drivable Area Segmentation', overlay)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                
                framecnt += 1
                if framecnt % 30 == 0:
                    logger.info(f"Processed {framecnt}/{total_frames} frames")
        
        finally:
            cap.release()
            if out_writer:
                out_writer.release()
            cv2.destroyAllWindows()
            
            if fps_list:
                logger.info(f"\nVideo processing completed.")
                logger.info(f"Total frames: {framecnt}")
                logger.info(f"Average FPS: {np.mean(fps_list):.2f}")
    
    def infer_webcam(self, duration=30):
        """
        Run real-time inference on webcam.
        
        Args:
            duration: Duration in seconds (0 for infinite)
        """
        # Open webcam
        cap = cv2.VideoCapture(config.WEBCAM_DEVICE)
        if not cap.isOpened():
            logger.error(f"Failed to open webcam {config.WEBCAM_DEVICE}")
            return
        
        logger.info(f"Webcam opened. Press 'q' to quit.")
        
        start_time = time.time()
        fps_list = []
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Inference
                pred_mask, avg_fps = self.predict(frame)
                fps_list.append(avg_fps)
                
                # Create overlay
                overlay = self._create_overlay(frame, pred_mask, alpha=0.5)
                
                # Add FPS
                if config.SHOW_FPS:
                    cv2.putText(
                        overlay,
                        f"FPS: {avg_fps:.1f}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0,
                        (0, 255, 0),
                        2
                    )
                
                # Display
                cv2.imshow('Drivable Area Segmentation (Webcam)', overlay)
                
                # Check timeout
                if duration > 0 and (time.time() - start_time) > duration:
                    break
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            
            if fps_list:
                logger.info(f"Webcam session ended.")
                logger.info(f"Average FPS: {np.mean(fps_list):.2f}")


# ============================================================================
# COMMAND LINE INTERFACE
# ============================================================================

def main():
    """Command line interface"""
    parser = argparse.ArgumentParser(
        description='Drivable area segmentation inference'
    )
    
    parser.add_argument(
        '--model', type=str, required=True,
        help='Path to model weights'
    )
    
    # Input options
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        '--image', type=str,
        help='Path to input image'
    )
    input_group.add_argument(
        '--image_dir', type=str,
        help='Directory containing input images'
    )
    input_group.add_argument(
        '--video', type=str,
        help='Path to input video'
    )
    input_group.add_argument(
        '--webcam', action='store_true',
        help='Use webcam for real-time inference'
    )
    
    parser.add_argument(
        '--output_dir', type=str, default='./predictions',
        help='Output directory for results'
    )
    parser.add_argument(
        '--device', type=str, default='cuda',
        choices=['cuda', 'cpu'],
        help='Device to use (cuda or cpu)'
    )
    parser.add_argument(
        '--image_size', type=int, default=256,
        help='Input image size'
    )
    parser.add_argument(
        '--webcam_duration', type=int, default=0,
        help='Webcam duration in seconds (0 for infinite)'
    )
    parser.add_argument(
        '--no_overlay', action='store_true',
        help='Disable overlay visualization'
    )
    
    args = parser.parse_args()
    
    # Initialize inference engine
    inferencer = SegmentationInference(
        args.model,
        device=args.device,
        image_size=args.image_size
    )
    
    # Run inference based on input type
    try:
        if args.image:
            inferencer.infer_image(
                args.image,
                output_dir=args.output_dir,
                show_overlay=not args.no_overlay
            )
        
        elif args.image_dir:
            inferencer.infer_batch(
                args.image_dir,
                args.output_dir,
                show_overlay=not args.no_overlay
            )
        
        elif args.video:
            inferencer.infer_video(
                args.video,
                output_dir=args.output_dir,
                show_video=True
            )
        
        elif args.webcam:
            inferencer.infer_webcam(duration=args.webcam_duration)
    
    except Exception as e:
        logger.error(f"Error during inference: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
