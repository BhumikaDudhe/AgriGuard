# src/preprocess.py
"""
Image Preprocessing Pipeline for Crop Disease Detection
Handles: resize, denoise, normalize, brightness/contrast, background removal, augmentation
"""

import cv2
import numpy as np
from PIL import Image, ImageEnhance
import io


IMG_SIZE = (224, 224)  # Standard CNN input size


def load_image(image_input):
    """
    Load image from file path, bytes, or PIL Image.
    Returns numpy array (H, W, 3) uint8.
    """
    if isinstance(image_input, str):
        img = cv2.imread(image_input)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif isinstance(image_input, bytes):
        np_arr = np.frombuffer(image_input, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif isinstance(image_input, Image.Image):
        img = np.array(image_input.convert("RGB"))
    else:
        raise ValueError("Unsupported image input type.")
    return img


def resize_image(img, size=IMG_SIZE):
    """Step 1: Resize image to fixed size for CNN input."""
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def remove_noise(img):
    """Step 2: Remove noise using Gaussian blur + bilateral filter."""
    # Bilateral filter preserves edges while removing noise
    denoised = cv2.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)
    return denoised


def normalize_pixels(img):
    """Step 3: Normalize pixel values to [0, 1] range."""
    return img.astype(np.float32) / 255.0


def adjust_brightness_contrast(img, alpha=1.2, beta=10):
    """
    Step 4: Adjust brightness and contrast.
    alpha: contrast (1.0 = no change)
    beta: brightness (0 = no change)
    """
    adjusted = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    return adjusted


def remove_background(img):
    """
    Step 5 (Optional): Simple background removal using GrabCut.
    Focuses on the leaf region by masking background.
    """
    mask = np.zeros(img.shape[:2], np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    # Define a rect around center of the image (assumed leaf area)
    h, w = img.shape[:2]
    rect = (int(w * 0.05), int(h * 0.05), int(w * 0.9), int(h * 0.9))

    try:
        cv2.grabCut(img, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
        mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype(np.uint8)
        result = img * mask2[:, :, np.newaxis]
        # If result is mostly black (GrabCut failed), return original
        if result.sum() < img.sum() * 0.1:
            return img
        return result
    except Exception:
        return img  # Fallback to original if GrabCut fails


def preprocess_for_prediction(image_input, remove_bg=False):
    """
    Full preprocessing pipeline for inference (prediction).
    Returns normalized numpy array ready for CNN input.
    Shape: (1, 224, 224, 3)
    """
    img = load_image(image_input)
    img = resize_image(img)
    img = remove_noise(img)
    img = adjust_brightness_contrast(img)
    if remove_bg:
        img = remove_background(img)
    img_normalized = normalize_pixels(img)
    return np.expand_dims(img_normalized, axis=0)  # Add batch dimension


# ---- Data Augmentation (used only during training) ----
from tensorflow.keras.preprocessing.image import ImageDataGenerator


def get_train_datagen():
    """
    Step 6: Augmentation generator for training to prevent overfitting.
    Applies random rotations, flips, zoom etc.
    """
    return ImageDataGenerator(
        rotation_range=30,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.15,
        zoom_range=0.2,
        horizontal_flip=True,
        vertical_flip=False,
        brightness_range=[0.8, 1.2],
        fill_mode='nearest',
        rescale=1.0 / 255.0,
        validation_split=0.2
    )


def get_val_datagen():
    """Validation generator - only rescale, no augmentation."""
    return ImageDataGenerator(
        rescale=1.0 / 255.0,
        validation_split=0.2
    )
