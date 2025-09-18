import cv2
import numpy as np
from PIL import Image

def preprocess_image(path: str):
    """
    Preprocess medical images:
    - Resize to 224x224
    - Convert to grayscale (if applicable)
    - Reduce noise
    - Apply CLAHE (contrast enhancement)
    """
    img = cv2.imread(path, cv2.IMREAD_COLOR)

    # Resize to standard size
    img = cv2.resize(img, (224, 224))

    # Convert to grayscale (common for medical scans)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Noise reduction (Gaussian blur)
    denoised = cv2.GaussianBlur(gray, (5, 5), 0)

    # Contrast Limited Adaptive Histogram Equalization (CLAHE)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    # Return as PIL image (for embedding models)
    pil_img = Image.fromarray(enhanced).convert("RGB")

    return pil_img
