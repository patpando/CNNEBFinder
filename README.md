# CNN Object Detection System - User Manual

## Overview

This system provides a comprehensive pipeline for detecting and analyzing objects in microscopy images using deep learning. It consists of three main components:

1. **Interactive Image Annotator** - GUI tool for manual annotation and visualization
2. **CNN Training Pipeline** - Automated model training with configurable preprocessing
3. **Inference Engine** - Batch prediction on new images

**Applications:** While originally designed for Extranuclear DNA Bodies (EBs) in Tetrahymena, this system can detect any small objects in TIFF microscopy images, including:
- Cellular organelles (nuclei, mitochondria, vesicles)
- Fluorescent puncta and foci
- Protein aggregates and particles
- Cell colonies or individual cells
- Any other discrete features in microscopy data

---

## Installation

### Requirements
```bash
pip install numpy pandas matplotlib opencv-python tifffile pillow scikit-learn seaborn
pip install torch torchvision  # PyTorch - visit pytorch.org for GPU-specific installation
pip install ipywidgets jupyterlab  # For interactive annotator
```

### Jupyter Setup (for Interactive Annotator)
```python
# Run this in the first cell of your notebook
%matplotlib widget
jupyter labextension install @jupyter-widgets/jupyterlab-manager jupyter-matplotlib
```

---

# Component 1: Interactive Image Annotator

**Purpose:** Manual annotation, visualization, and quality control of object detection results.

## Key Features
- **Multi-format Support**: Load single TIFF files or entire folders
- **Z-stack Navigation**: Browse through multi-channel, multi-slice images
- **Preprocessing Preview**: Real-time visualization of image enhancement effects
- **Annotation Management**: Add, delete, and filter coordinate annotations
- **Comparison Mode**: Side-by-side comparison of different preprocessing settings
- **CSV Integration**: Load existing annotations, add new ones, export results

## Quick Start

```python
# Initialize the annotator
visualizer = AdvancedImageAnnotator()
visualizer.display_ui()
```

## Workflow

### 1. Loading Images
- **Single File**: Enter path to `.tif`/`.tiff` file
  ```
  C:\path\to\image.tif
  ```
- **Folder Mode**: Enter folder path to browse multiple images
  ```
  C:\path\to\image_folder
  ```
- Click **"Load Source"**
- Use **"<< Prev"** / **"Next >>"** buttons for folder navigation

### 2. Loading Annotations (Optional)
- Enter CSV path in "CSV Path" field
- Click **"Load CSV"**
- The tool auto-detects headers and column mappings
- Handles blank slice/channel values (treated as "match all")

**Expected CSV Format:**
```csv
image_filename,slice_index,channel_index,center_x,center_y,patch_x_start,patch_y_start,confidence_score
image_001.tif,5,1,234.5,456.2,220,442,0.95
image_001.tif,,1,123.4,567.8,110,555,0.87
```
*Note: Blank `slice_index` means the annotation applies to all slices*

### 3. Image Navigation & Adjustment
- **Channel Selector**: Choose fluorescence channel (0-indexed in UI)
- **Z-Slice Selector**: Navigate through Z-stack
- **Brightness/Contrast**: Fine-tune display (-1.0 to +1.0 / 0.1 to 3.0)
- **Reset B/C**: Return to default brightness/contrast
<img width="1362" height="341" alt="image" src="https://github.com/user-attachments/assets/f3059bbe-8687-49d5-89c7-0ffdced4f62b" />

### 4. Preprocessing Options (Tab: "Preproc & Compare")

**Primary Methods** (mutually exclusive):
- **DoG (Difference of Gaussians)**: Edge enhancement
  - Sigma1: 0.5-10.0 (smaller details)
  - Sigma2: 1.0-20.0 (larger structures, must be > Sigma1)
<img width="1362" height="366" alt="image" src="https://github.com/user-attachments/assets/9dc8a562-ee6e-42e1-b240-a138196b201f" />

  
- **Top-hat**: Background subtraction
  - SE Size: 3-51 (structuring element size, odd numbers)
  - Iterations: 1-10 (number of morphological operations)
<img width="1368" height="417" alt="image" src="https://github.com/user-attachments/assets/ef0f7e76-cdbb-4a74-9e63-177d9717be92" />


**Enhancement Methods** (can be combined):
- **CLAHE**: Contrast enhancement
  - Clip Limit: 0.5-10.0 (higher = more contrast)
  - Grid Size: 1-16 (tile size for local enhancement)
 
<img width="1337" height="420" alt="image" src="https://github.com/user-attachments/assets/e4713b6b-39bb-415a-95db-f598ba10d5c1" />

  
- **Gaussian Blur**: Noise reduction
  - Kernel Size: 3-21 (blur amount, odd numbers)
  - Sigma: 0.1-5.0 (blur strength)
<img width="1334" height="427" alt="image" src="https://github.com/user-attachments/assets/7da0137d-5564-4d28-a3c0-a6a9892ce84c" />


**Processing Order**: DoG/Top-hat → CLAHE → Gaussian Blur

### 5. Comparison Mode
1. Adjust preprocessing parameters
2. Click **"Add to Compare"** (up to 4 sets)
3. Click **"Show Comparisons"** to view side-by-side
4. Click **"Update Display"** to return to main view
5. Click **"Clear Comparisons"** to reset

### 6. Manual Annotation

**Adding Points:**
1. Click **"Start Adding Points"** (button turns red)
2. Click on the **Processed Slice** image where objects are located
3. New points appear immediately (marked as session points)
4. Click **"Stop Adding Points"** when done

**Deleting Points:**
1. Click **"Start Deleting Points"**
2. Click near any point (within 5 pixels tolerance)
3. Point is removed from display
4. Click **"Stop Deleting Points"** when done

**Display Options** (Tab: "Annotations"):
- **Show Centers**: Toggle center point visibility
- **Show Patches**: Toggle patch corner markers
- **Pt Size**: 5-50 (marker size)
- **Colors**: Choose colors for centers/patches
- **Confidence ≥**: Filter by confidence threshold (0.0-1.0)

<img width="1330" height="383" alt="image" src="https://github.com/user-attachments/assets/ec855776-8bc5-4702-afa1-8681610d7add" />


### 7. Saving Work
- **Save CSV**: Exports all annotations (existing + session)
  - Auto-deduplicates based on image/slice/channel/coordinates
  - Adds standard headers if missing
  - Saves to path in "CSV Path" field or default location
  
- **Export Displayed Image**: Saves current view as PNG
  - Includes annotations overlaid on image
  - Filename: `{image_name}_S{slice}_C{channel}_annotated_display.png`

- **Clear Session Points**: Removes manually added points (not saved to CSV yet)

## Tips & Best Practices

1. **For Z-stacks**: Start with max projection (`Z_PROJECTION = 'max'`) to see all objects
2. **Preprocessing**: 
   - Use DoG for small, bright objects (puncta, spots)
   - Use Top-hat for larger objects with uneven background
   - CLAHE helps with low-contrast images
3. **Annotation Quality**: 
   - Zoom in (matplotlib toolbar) for precise placement
   - Use comparison mode to find optimal preprocessing
   - Filter by confidence to focus on high-quality predictions
4. **Performance**: Folder mode is faster for batch review than reloading individual files

---

# Component 2: CNN Training Pipeline

**Purpose:** Train a convolutional neural network to automatically detect objects in preprocessed images.

## Architecture
- **Model**: SimplePatchClassifier (CNN with 3-4 conv blocks)
- **Input**: 50×50 grayscale patches (configurable)
- **Output**: Binary classification (Object vs. Background)
- **Backbone**: Conv→ReLU→BatchNorm→MaxPool blocks with dropout

## Training Data Requirements

**Folder Structure:**
```
IMG_DIR/
├── train/
│   ├── image_001.tif
│   ├── image_002.tif
│   └── ...
├── val/
│   ├── image_010.tif
│   └── ...
└── annotations.csv
```

**CSV Format:**
```csv
Label,Quality1,Area1,Intensity1,x1,y1,Quality2,Area2,...
image_001,G,45.2,1234,120.5,340.2,B,,890,230.8,410.5,...
```

**Quality Codes:**
- `G` (Good): High-quality object with area measurement (used for adaptive patching)
- `B` (Bad): Lower quality but valid object
- `S` (Saturated): Bright object (still used in training)

## Configuration (AppConfig class)

### Critical Settings

```python
class AppConfig:
    # Paths
    IMG_DIR = r"C:\path\to\images"
    ANNOTATIONS_FILENAME = "annotations.csv"
    TRAIN_DIR_NAME = 'train'
    VAL_DIR_NAME = 'val'
    
    # Image Properties
    DAPI_CHANNEL_1_IDX = 2  # 1-indexed channel number (adjust for your data)
    PIXEL_SIZE_UM = 0.1704545  # microns per pixel (get from microscope)
    CSV_AREA_UNIT_IS_UM2 = True  # If False, assumes area is in pixels²
    
    # Z-Stack Handling
    Z_PROJECTION = 'max'  # 'max', 'mean', 'min', or None (single slice)
    
    # Model
    CNN_PATCH_SIZE = 50  # Must match inference config (adjust for object size)
    NUM_CLASSES = 2  # Object (1) vs Background (0)
    
    # Training
    BATCH_SIZE = 32
    NUM_EPOCHS = 30
    LEARNING_RATE = 1e-4
```


```python
    # Enable/Disable
    APPLY_PREPROCESSING = True
    PREPROCESS_USE_DOG = False  # Difference of Gaussians
    PREPROCESS_USE_TOPHAT = True  # Morphological top-hat
    PREPROCESS_USE_CLAHE = True  # Contrast enhancement
    PREPROCESS_USE_GAUSSIAN_BLUR = True  # Final smoothing
    
    # DoG Parameters (if enabled)
    PREPROCESS_DOG_SIGMA1 = 1.0
    PREPROCESS_DOG_SIGMA2 = 3.0  # Must be > SIGMA1
    
    # Top-hat Parameters (if enabled)
    PREPROCESS_TOPHAT_SE_SIZE = 11  # Odd number
    
    # CLAHE Parameters (if enabled)
    PREPROCESS_CLAHE_CLIP_LIMIT = 3.0
    PREPROCESS_CLAHE_TILE_GRID_SIZE = (4, 4)
    
    # Gaussian Parameters (if enabled)
    PREPROCESS_GAUSSIAN_KSIZE = 3  # Odd number
    PREPROCESS_GAUSSIAN_SIGMA = 0.5
```

### Patch Extraction Strategy

```python
    # Adaptive Positive Patch Extraction
    ADAPTIVE_EXPANSION_FACTOR = 2.0  # Box size = 2 × (2 × object_radius)
    ADAPTIVE_DEFAULT_EB_RADIUS_PX = 5  # Used for 'B'/'S' quality objects (adjust for your object size)
    
    # Negative Sampling
    ADAPTIVE_NUM_NEGATIVE_MULTIPLIER = 3.0  # Negatives per positive
    NEGATIVE_SAMPLING_POOL_FACTOR = 5  # Candidate pool multiplier
    BRIGHT_NEGATIVE_RATIO = 0.5  # Portion of brightest negatives
    GENERATE_NEGATIVES_EVEN_IF_NO_POSITIVES = True
    MIN_NEGATIVES_IF_NO_POSITIVES = 10
```
Notes about patches extraction: 
There are x times as many negative examples as positive and 50% of negative examples are "bright". The amount of actually sampled pixels is a circle based on the "Area" value in FIJITA CSV, if the quality is good. If the EB quality is bad, then a default radius is used.
### Preprocessing Settings
### Loss Function Configuration

```python
    LOSS_TYPE = "combined"  # Options: "ce", "focal", "dice", "combined"
    
    # Cross-Entropy Weights [NoObject, Object]
    LOSS_CE_WEIGHTS = [1.0, 5.0]  # Higher weight for rare object class
    
    # Focal Loss Parameters
    LOSS_FOCAL_ALPHA = 0.9  # Weight for positive class
    LOSS_FOCAL_GAMMA = 2.0  # Focus on hard examples
    
    # Dice Loss Parameters
    LOSS_DICE_SMOOTH = 1e-6
    LOSS_DICE_TARGET_CLASS_IDX = 1  # Focus on object class
    
    # Combined Loss Weights
    LOSS_WEIGHT_CE = 0.4
    LOSS_WEIGHT_FOCAL = 0.4
    LOSS_WEIGHT_DICE = 0.2
```

## Running Training

```python
# Ensure all paths in AppConfig are correct
python training_script.py  # Or run in Jupyter notebook

# Training will:
# 1. Load and preprocess images
# 2. Extract adaptive patches
# 3. Train model with validation
# 4. Save best model based on validation loss
# 5. Generate training plots and confusion matrix
```

## Output Files

- `best_patch_model_loss_{LOSS_TYPE}.pth` - Best model during training (lowest val loss)
- `eb_patch_classifier_cnn{SIZE}_loss_{LOSS_TYPE}2.pth` - Final model (last epoch)
- Training plots: Loss, accuracy, and learning rate curves
- Confusion matrix and classification report (if validation set exists)

## Interpreting Results

**Good Training Indicators:**
- Validation accuracy > 85%
- Training and validation loss converge
- Object class recall > 0.8 (catching most true objects)
- Object class precision > 0.7 (not too many false positives)

**Warning Signs:**
- Validation loss increases while training loss decreases (overfitting)
- Object class recall < 0.5 (missing too many objects)
- High number of false positives (low precision)

**Solutions:**
- Increase `LOSS_CE_WEIGHTS[1]` or `LOSS_FOCAL_ALPHA` to focus on object class
- Adjust preprocessing to enhance object visibility
- Increase training data or data augmentation
- Reduce `LEARNING_RATE` or add more regularization

---

# Component 3: Inference Engine

**Purpose:** Apply trained model to new images and generate coordinate predictions.

## Configuration

```python
INFERENCE_CONFIG_DICT = {
    # Model & Paths
    'model_path': r"C:\path\to\best_patch_model_loss_combined.pth",
    'test_img_dir': r"C:\path\to\test_images",
    'output_csv_path': r"C:\path\to\predictions.csv",
    
    # Model Settings (must match training)
    'CNN_PATCH_SIZE': 50,
    'NUM_CLASSES': 2,
    
    # Detection Parameters
    'stride': 5,  # Sliding window step size (smaller = more thorough, slower)
    'prediction_threshold': 0.5,  # Confidence cutoff (0.0-1.0)
    'nms_iou_threshold': 0.3,  # Non-max suppression overlap threshold
    
    # Image Loading (should match training)
    'dapi_channel_1_idx': 2,  # Adjust for your target channel
    'z_projection': 'max',
    
    # Preprocessing (MUST EXACTLY MATCH TRAINING CONFIG)
    'APPLY_PREPROCESSING': True,
    'PREPROCESS_USE_DOG': False,
    'PREPROCESS_USE_TOPHAT': True,
    'PREPROCESS_TOPHAT_SE_SIZE': 11,
    'PREPROCESS_USE_CLAHE': True,
    'PREPROCESS_CLAHE_CLIP_LIMIT': 3.0,
    'PREPROCESS_CLAHE_TILE_GRID_SIZE': (4, 4),
    'PREPROCESS_USE_GAUSSIAN_BLUR': True,
    'PREPROCESS_GAUSSIAN_KSIZE': 3,
    'PREPROCESS_GAUSSIAN_SIGMA': 0.5,
    
    # Performance
    'device': torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
    'inference_model_batch_size': 32,
}
```

## Running Inference

```python
python inference_script.py

# Or in Python:
run_inference_on_test_folder(INFERENCE_CONFIG_DICT)
```

## Output CSV Format

```csv
image_filename,center_x,center_y,confidence_score,patch_x_start,patch_y_start
test_001.tif,234.5,456.2,0.9523,220.0,442.0
test_001.tif,567.8,234.1,0.8741,553.0,220.0
test_002.tif,123.4,789.0,0.9201,109.0,775.0
```

## Parameter Tuning

### Detection Sensitivity

**To find MORE objects (higher recall):**
```python
'prediction_threshold': 0.3,  # Lower threshold (was 0.5)
'nms_iou_threshold': 0.2,     # More aggressive NMS (was 0.3)
'stride': 3,                   # Smaller stride (was 5)
```

**To find FEWER false positives (higher precision):**
```python
'prediction_threshold': 0.7,  # Higher threshold
'nms_iou_threshold': 0.4,     # Less aggressive NMS
'stride': 8,                   # Larger stride (faster)
```

### Speed vs. Accuracy Trade-off

- `stride = 1`: Most thorough, ~25x slower
- `stride = 5`: Balanced (default)
- `stride = 10`: Fast, may miss small objects

---

# Configuration Guide

## Matching Training and Inference Configs

**⚠️ CRITICAL**: These settings must be identical:

| Setting | Training (AppConfig) | Inference (INFERENCE_CONFIG_DICT) |
|---------|---------------------|-----------------------------------|
| Patch Size | `CNN_PATCH_SIZE = 50` | `'CNN_PATCH_SIZE': 50` |
| Channel | `DAPI_CHANNEL_1_IDX = 2` | `'dapi_channel_1_idx': 2` |
| Z-Projection | `Z_PROJECTION = 'max'` | `'z_projection': 'max'` |
| **All preprocessing settings** | `PREPROCESS_*` | `'PREPROCESS_*'` |

**Mismatch symptoms:**
- Very low confidence scores
- Model detects nothing
- Excessive false positives

## Preprocessing Strategy Selection

**Use DoG when:**
- Objects are small bright spots (< 20 pixels diameter)
- Background is relatively uniform
- Need edge enhancement

**Use Top-hat when:**
- Objects are larger structures (> 20 pixels)
- Significant background gradients/unevenness
- Objects appear as "bumps" above background

**Always use CLAHE when:**
- Image contrast is poor
- Intensity varies across field of view

**Use Gaussian Blur when:**
- Images are noisy
- Want to smooth small artifacts
- **Apply last** in the pipeline

## Area Unit Conversion

If your CSV has object areas in µm²:
```python
# Training config
PIXEL_SIZE_UM = 0.1704545  # Get from microscope metadata
CSV_AREA_UNIT_IS_UM2 = True

# The system automatically converts:
# radius_pixels = sqrt(area_um2 / (pixel_size_um^2 * π))
```

If your CSV has areas in pixels²:
```python
CSV_AREA_UNIT_IS_UM2 = False
# radius_pixels = sqrt(area_pixels / π)
```

## Adapting to Different Object Types

**For different object sizes:**
- Adjust `CNN_PATCH_SIZE` (30-100 pixels recommended)
- Modify `ADAPTIVE_DEFAULT_EB_RADIUS_PX` to match typical object radius
- Change `ADAPTIVE_EXPANSION_FACTOR` (1.5-3.0) to capture full object

**For different imaging modalities:**
- Adjust `DAPI_CHANNEL_1_IDX` to your target fluorescence channel
- Modify preprocessing parameters based on image characteristics
- Test preprocessing in annotator before training

**For non-fluorescence images:**
- System works with any grayscale TIFF images
- Adjust preprocessing to enhance object contrast
- May need to modify brightness/contrast normalization

---

# Troubleshooting

## Interactive Annotator

**Problem**: "No image loaded" error
- **Solution**: Check file path uses raw string `r"C:\path"` or forward slashes `C:/path`

**Problem**: Annotations not showing
- **Solution**: 
  - Verify image filename in CSV matches exactly (case-sensitive)
  - Check slice/channel indices are correct (0-indexed in code, may be 1-indexed in CSV)
  - Adjust confidence threshold slider

**Problem**: "NaN" in slice/channel columns causes issues
- **Solution**: Leave cells blank in CSV instead of writing "NaN"

**Problem**: Slow performance with large images
- **Solution**: Use Z-projection instead of browsing all slices

## Training

**Problem**: "No data in train_loader"
- **Check**: 
  1. Images are in `train/` subfolder
  2. CSV has entries with `Label` column matching image names (without .tif)
  3. At least one object quality is 'G', 'B', or 'S'

**Problem**: NaN/Inf loss during training
- **Solution**:
  1. Lower learning rate: `LEARNING_RATE = 5e-5`
  2. Check for extreme preprocessing values
  3. Reduce loss weights if using combined loss

**Problem**: Model only predicts one class
- **Solution**:
  1. Increase `LOSS_CE_WEIGHTS[1]` (object class weight)
  2. Set `LOSS_FOCAL_ALPHA = 0.75-0.9` (higher for rare class)
  3. Check training data balance (aim for 1:2 to 1:5 positive:negative ratio)

**Problem**: Validation accuracy stuck at ~50%
- **Check**:
  1. Preprocessing settings make objects visible
  2. `ADAPTIVE_EXPANSION_FACTOR` captures full object (try 2.5-3.0)
  3. Training/validation data quality

## Inference

**Problem**: Model finds nothing (0 predictions)
- **Check**:
  1. Preprocessing config matches training **exactly**
  2. `CNN_PATCH_SIZE` matches training
  3. Try lowering `prediction_threshold` to 0.3
  4. Verify test images are similar quality to training data

**Problem**: Too many false positives
- **Solution**:
  1. Increase `prediction_threshold` to 0.6-0.7
  2. Increase `nms_iou_threshold` to 0.4-0.5
  3. Retrain with more negative examples

**Problem**: Missing some obvious objects
- **Solution**:
  1. Decrease `stride` to 3-4
  2. Lower `prediction_threshold` to 0.4
  3. Check if missed objects are different size/intensity than training data

**Problem**: Very slow inference
- **Solution**:
  1. Increase `stride` to 8-10
  2. Increase `inference_model_batch_size` to 64-128
  3. Use GPU: ensure `torch.cuda.is_available()` returns True

## GPU Issues

**Problem**: "CUDA out of memory"
- **Solution**:
  1. Reduce `BATCH_SIZE` in training config
  2. Reduce `inference_model_batch_size` in inference config
  3. Use smaller images or reduce `CNN_PATCH_SIZE`

**Problem**: GPU not being used
- **Check**:
  ```python
  import torch
  print(torch.cuda.is_available())  # Should be True
  print(torch.cuda.device_count())   # Should be > 0
  ```
- **Solution**: Reinstall PyTorch with CUDA support from pytorch.org

---

# Best Practices

## For Best Detection Results:

**Training Data Quality:**
- Annotate at least 20-30 diverse images
- Include variations in object size, intensity, and background
- Mark clear negatives (background regions) in some images

**Preprocessing Consistency:**
- Test preprocessing in annotator first
- Use same settings for training AND inference
- Document your preprocessing choices

**Model Validation:**
- Always use a separate validation set (20-30% of data)
- Check confusion matrix for class balance
- Manually verify predictions on a few test images

**Iterative Refinement:**
- Start with default settings
- Adjust based on validation metrics
- Re-annotate difficult cases identified by model

## Recommended Workflow:

1. **Explore** (Annotator): Review data, test preprocessing
2. **Annotate** (Annotator): Mark 30-50 images with varied conditions
3. **Train** (Training Pipeline): Use balanced loss, monitor validation
4. **Validate** (Annotator): Load predictions, compare to truth
5. **Refine** (Repeat): Adjust hyperparameters or add more annotations
6. **Deploy** (Inference): Process full dataset with best model

---

# Contact & Support

For issues or questions:
- Check configuration settings match between training/inference
- Review error messages carefully (file paths, array shapes, data types)
- Verify data formats match expected structure
- Test with a small subset of data first

**Common Resources:**
- PyTorch Documentation: https://pytorch.org/docs
- OpenCV Morphology: https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html
- Training Metrics Guide: https://scikit-learn.org/stable/modules/model_evaluation.html

---

*Document Version 1.0 - Compatible with provided codebase*
*Versatile object detection for TIFF microscopy images of any type*
