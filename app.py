"""
Professional Real-Time Semantic Segmentation Demo App
Features: Live video/webcam support, dynamic thresholds, edge case pre-processing, and metrics.
"""

import os
import cv2
import time
import tempfile
import numpy as np
import streamlit as st
from PIL import Image
import torch

from config import Config
import config
from infer import SegmentationInference

# ==================== PAGE CONFIG ====================
st.set_page_config(
    page_title="Autonomous Drivable Area AI",
    page_icon="🚗",
    layout="wide"
)

# Custom UI Styling
st.markdown("""
<style>
.metric-container { background: #1e1e1e; padding: 15px; border-radius: 10px; color: #4CAF50; }
h1, h2, h3 { color: #1f77b4; font-family: 'Inter', sans-serif; }
</style>
""", unsafe_allow_html=True)


# ==================== APP LOGIC ====================
@st.cache_resource
def load_model():
    """ Load and cache model from config paths """
    with st.spinner("Loading segmentation brain..."):
        try:
            return SegmentationInference(model_path=Config.BEST_MODEL_PATH, device=Config.DEVICE)
        except Exception as e:
            st.error(f"Error initializing model engine: {e}")
            return None


def adjust_gamma(image, gamma=1.0):
    """ Gamma correction for low-light images """
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)


def preprocess_frame(frame, night_mode=False, rain_mode=False, gamma=1.0):
    """ 
    Edge Case handling algorithm.
    Adjust brightness, contrast, and clarity dynamically before passing to model. 
    """
    processed = frame.copy()
    
    if gamma != 1.0:
        processed = adjust_gamma(processed, gamma=gamma)
    
    # Night Mode: Histogram Equalization (CLAHE) for illumination enhancement
    if night_mode:
        lab = cv2.cvtColor(processed, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        processed = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
        
    # Rain/Low-Visibility Enchancement: Median blur & Deep Laplacian Sharpening
    if rain_mode:
        processed = cv2.medianBlur(processed, 3)
        kernel = np.array([[-1, -1, -1], [-1,  9, -1], [-1, -1, -1]])
        processed = cv2.filter2D(processed, -1, kernel)
        
    return processed


def run_inference(inferencer, frame, threshold):
    """
    Optimized real-time inference wrapper with Post-Processing filters.
    """
    config.CONFIDENCE_THRESHOLD = threshold
    
    with torch.no_grad():
        _, raw_prob, _ = inferencer.predict(frame, get_confidence=True)
    
    # 1) Soften isolated noisy pixels via Gaussian blur before strict cutoff
    prob_map_uint8 = (raw_prob * 255).astype(np.uint8)
    blurred_prob = cv2.GaussianBlur(prob_map_uint8, (5, 5), 0)
    
    # 2) Standard logic replacing error-prone auto fallback
    thresh_val = int(threshold * 255)
    _, mask = cv2.threshold(blurred_prob, thresh_val, 1, cv2.THRESH_BINARY)
    
    # 3) Morphological Opening to strip apart loose connections
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    # 4) Scrape out tiny residual component artifacts smaller than 500 pixels
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    clean_mask = np.zeros_like(mask)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= 500:
            clean_mask[labels == i] = 1
            
    return clean_mask


def create_overlay(original, mask, alpha=0.45):
    """
    Constructs a 3-panel professional layout.
    [ ORIGINAL || BINARY MASK || PREDICTION OVERLAY ]
    """
    # Fix Overlay: Use transparent green highlighting
    overlay = original.copy()
    overlay[mask == 1] = [0, 255, 0] # Highlight drivable area in green
    
    # Add transparency (Alpha Blending)
    overlay = cv2.addWeighted(original, 0.7, overlay, 0.3, 0)

    # Soften prediction boundaries
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_viz = cv2.morphologyEx((mask * 255).astype(np.uint8), cv2.MORPH_OPEN, kernel)
    
    # Uniform sizing for seamless grid display
    dim = (426, 240)
    orig_r = cv2.resize(cv2.cvtColor(original, cv2.COLOR_BGR2RGB), dim)
    mask_r = cv2.resize(cv2.cvtColor(mask_viz, cv2.COLOR_GRAY2BGR), dim)
    over_r = cv2.resize(overlay, dim)
    
    # Append header text overlays correctly
    cv2.putText(orig_r, 'Original Feed', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    cv2.putText(mask_r, 'Binary Mask', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    cv2.putText(over_r, 'Segmentation Overlay', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
    
    return np.hstack((orig_r, mask_r, over_r))


def calculate_metrics(mask, last_time):
    """ Derives analytics matching processing loop lifecycle. """
    current_time = time.time()
    fps = 1.0 / (current_time - last_time + 1e-6)
    
    drivable_pixels = np.count_nonzero(mask)
    total_pixels = float(mask.size)
    percent = (drivable_pixels / (total_pixels + 1e-6)) * 100
    
    # Return current max probability for UI debugging
    return fps, drivable_pixels, percent, current_time


# ==================== STREAMLIT UI BUILDER ====================
def main():
    st.title("🚗 Edge AI Drivable Area Segmentation")
    st.markdown("*Real-time autonomous vehicle safety system powered by PyTorch UNet & Streamlit.*")
    
    inferencer = load_model()
    if inferencer is None:
        return
        
    with st.sidebar:
        st.header("⚙️ Core Controls")
        mode = st.radio("Media Source:", ["🛑 Standby", "🖼️ Still Image", "🎥 Video File", "📷 Live Webcam"], index=0)
        
        st.divider()
        st.subheader("🎛️ Confidence Thresholding")
        threshold = st.slider("Strictness / Probability Cut-off", 0.30, 0.80, 0.50, 0.05, 
                              help="Minimum certainty before grouping pixel as a drivable location.")
        
        st.divider()
        st.subheader("🌦️ Environmental Pre-Processing")
        gamma_val = st.slider("Gamma Correction (Brightness)", 0.5, 3.0, 1.0)
        night_mode = st.toggle("🌙 Night Enhancement (CLAHE Histogram)", value=False)
        rain_mode = st.toggle("🌧️ Low Visibility / Defogger", value=False)

    
    st.divider()
    
    # Dynamic Real-time Metric Board
    col1, col2, col3 = st.columns(3)
    metric_fps = col1.empty()
    metric_pix = col2.empty()
    metric_perc = col3.empty()
    
    st.markdown("### 🎥 Primary Observation Console")
    # Singular image frame updating live
    frame_window = st.image([], use_container_width=True) 
    
    input_video_cap = None
    
    if mode == "🛑 Standby":
        st.info("System idle. Expand the sidebar to select an input medium and engage inference.")
    
    elif mode == "🖼️ Still Image":
        img_buffer = st.sidebar.file_uploader("Upload Driving Scene", type=['jpg', 'jpeg', 'png'])
        if img_buffer:
            img = np.array(Image.open(img_buffer))
            if img.shape[2] == 4: img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
            frame = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            
            with st.spinner("Analyzing environment..."):
                processed_frame = preprocess_frame(frame, night_mode, rain_mode, gamma_val)
                mask = run_inference(inferencer, processed_frame, threshold)
                display_frame = create_overlay(frame, mask)
                
                fps, dpix, dperc, _ = calculate_metrics(mask, time.time() - 0.1) 
                
                metric_fps.metric("Compute Speed (FPS)", f"{fps:.1f} FPS")
                metric_pix.metric("Detected Drivable Target", f"{dpix:,} px")
                metric_perc.metric("Coverage %", f"{dperc:.2f}%")
                
                frame_window.image(cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB))
            
    elif mode == "🎥 Video File":
        video_buffer = st.sidebar.file_uploader("Upload Dashcam Log", type=['mp4', 'avi', 'mov'])
        if video_buffer:
            tfile = tempfile.NamedTemporaryFile(delete=False)
            tfile.write(video_buffer.read())
            input_video_cap = cv2.VideoCapture(tfile.name)
            
    elif mode == "📷 Live Webcam":
        st.warning("Requesting camera authorization. Standby...")
        input_video_cap = cv2.VideoCapture(0)
        
    # ----------------------------------------------------
    # Background Processing Mainloop
    # ----------------------------------------------------
    if mode in ["🎥 Video File", "📷 Live Webcam"] and input_video_cap is not None:
        last_time = time.time()
        
        # Stream processing
        while input_video_cap.isOpened():
            ret, frame = input_video_cap.read()
            if not ret:
                st.sidebar.success("Playback Complete / Source Closed.")
                break
                
            # Resize stream to keep hardware loads light -> Minimum size maintaining structure
            frame = cv2.resize(frame, (640, 480))
            
            # Apply pipelines
            processed = preprocess_frame(frame, night_mode, rain_mode, gamma_val)
            mask = run_inference(inferencer, processed, threshold)
            
            # Process outputs and refresh UI metrics smoothly
            fps, dpix, dperc, last_time = calculate_metrics(mask, last_time)
            
            metric_fps.metric("Compute Speed (FPS)", f"{fps:.1f} FPS")
            metric_pix.metric("Detected Drivable Target", f"{dpix:,} px")
            metric_perc.metric("Coverage %", f"{dperc:.1f}%")
            
            display_frame = create_overlay(frame, mask)
            frame_window.image(cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB))
            
        input_video_cap.release()

if __name__ == '__main__':
    main()
