"""
Illumination and Texture Normalization Preprocessor.

Eliminates shadows, uneven mobile lighting gradients, exposure variations,
and amplifies physical surface micro-texture using Difference-of-Gaussians (DoG)
bandpass filtering and CLAHE.
"""

from typing import Tuple
import numpy as np
import cv2


class TexturePreprocessor:
    """Preprocesses surface patches to achieve illumination and shadow invariance."""

    def __init__(
        self,
        dog_sigma1: float = 1.0,
        dog_sigma2: float = 6.0,
        clahe_clip_limit: float = 3.0,
        clahe_tile_grid_size: Tuple[int, int] = (8, 8)
    ):
        self.dog_sigma1 = dog_sigma1
        self.dog_sigma2 = dog_sigma2
        self.clahe = cv2.createCLAHE(
            clipLimit=clahe_clip_limit,
            tileGridSize=clahe_tile_grid_size
        )

    def to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """Converts BGR or RGBA image to 8-bit single-channel grayscale."""
        if len(image.shape) == 2:
            return image
        if image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def difference_of_gaussians(self, gray: np.ndarray) -> np.ndarray:
        """
        Applies a Difference-of-Gaussians (DoG) bandpass filter.
        
        Removes:
          1. Low-frequency illumination variations, shadows, and vignetting.
          2. High-frequency camera sensor noise.
          
        Enhances:
          Physical surface micro-texture (fibers, grain, scratches, speckles).
        """
        img_float = gray.astype(np.float32) / 255.0
        g1 = cv2.GaussianBlur(img_float, (0, 0), self.dog_sigma1)
        g2 = cv2.GaussianBlur(img_float, (0, 0), self.dog_sigma2)
        dog = g1 - g2
        
        # Normalize to [0, 255]
        mean = np.mean(dog)
        std = np.std(dog) + 1e-6
        normalized = (dog - mean) / (3.0 * std)  # truncate to +/- 3 sigma
        normalized = np.clip((normalized + 1.0) * 127.5, 0, 255).astype(np.uint8)
        return normalized

    def normalize_illumination(self, image: np.ndarray) -> np.ndarray:
        """
        Full illumination-invariant texture enhancement pipeline:
          Grayscale -> DoG Bandpass Filter -> CLAHE Equalization.
        """
        gray = self.to_grayscale(image)
        dog = self.difference_of_gaussians(gray)
        enhanced = self.clahe.apply(dog)
        return enhanced

    def compute_gradient_features(self, enhanced: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes Sobel gradient magnitude and orientation.
        Gradient features are inherently invariant to additive brightness shifts.
        """
        gx = cv2.Sobel(enhanced, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(enhanced, cv2.CV_32F, 0, 1, ksize=3)
        mag, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
        return mag, angle
