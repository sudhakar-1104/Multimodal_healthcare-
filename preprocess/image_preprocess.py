import cv2
import numpy as np
from PIL import Image

# Helper function to evaluate image quality (e.g., sharpness or contrast)
# This is a key part of the adaptive pipeline. We'll use a simple variance measure.
def _evaluate_image_quality(image):
    """
    Evaluates the quality of a preprocessed image based on its variance.
    Higher variance often indicates more detail and contrast.
    """
    # Ensure the image is in grayscale for a simple metric calculation
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return image.var()

# Preprocessing method 1: The original CLAHE-based method
def _clahe_preprocess(img):
    """Applies resizing, grayscale conversion, Gaussian blur, and CLAHE."""
    # Resize to standard size
    img = cv2.resize(img, (224, 224))
    # Convert to grayscale (common for medical scans)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Noise reduction (Gaussian blur)
    denoised = cv2.GaussianBlur(gray, (5, 5), 0)
    # Contrast Limited Adaptive Histogram Equalization (CLAHE)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    return enhanced

# Preprocessing method 2: Median filter for noise reduction
def _median_filter_preprocess(img):
    """Applies resizing, grayscale conversion, and a median filter for noise."""
    # Resize to standard size
    img = cv2.resize(img, (224, 224))
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Median filter is great for "salt-and-pepper" noise
    denoised = cv2.medianBlur(gray, 5)
    # Re-apply CLAHE for contrast, as it pairs well with any denoising
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    return enhanced

# Preprocessing method 3: A simple gamma correction for brightness/contrast
def _gamma_correction_preprocess(img, gamma=1.2):
    """Applies resizing, grayscale, and gamma correction."""
    img = cv2.resize(img, (224, 224))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Build a lookup table mapping pixel values [0, 255] to their gamma-corrected values
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    enhanced = cv2.LUT(gray, table)
    # Apply a little bit of Gaussian blur to remove any introduced noise
    enhanced = cv2.GaussianBlur(enhanced, (3, 3), 0)
    return enhanced


def preprocess_image(path: str):
    """
    Preprocess medical images by choosing the best method for the given image.
    This function now acts as an adaptive pipeline.
    """
    img = cv2.imread(path, cv2.IMREAD_COLOR)

    # Dictionary of available preprocessing methods
    # Each method is a function that takes an image and returns a processed image.
    preprocessing_methods = {
        "CLAHE": _clahe_preprocess,
        "Median Filter": _median_filter_preprocess,
        "Gamma Correction": _gamma_correction_preprocess,
    }

    best_processed_img = None
    best_score = -1
    best_method = ""

    # Iterate through all methods, evaluate, and select the best one
    for method_name, preprocess_func in preprocessing_methods.items():
        processed_img_cv2 = preprocess_func(img.copy())
        current_score = _evaluate_image_quality(processed_img_cv2)

        if current_score > best_score:
            best_score = current_score
            best_processed_img = processed_img_cv2
            best_method = method_name
    
    # Print the chosen method for debugging
    print(f"✔️ Selected preprocessing method: {best_method} with score: {best_score:.2f}")

    # Return as PIL image (for embedding models)
    # Ensure the image has 3 channels for consistency if the embedding model expects it.
    pil_img = Image.fromarray(best_processed_img).convert("RGB")
    return pil_img