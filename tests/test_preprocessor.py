"""
Tests for Texture Preprocessor and Illumination Normalization.
"""

import unittest
import numpy as np
import cv2

from visual_fingerprint.core.preprocessor import TexturePreprocessor


class TestTexturePreprocessor(unittest.TestCase):
    def setUp(self):
        self.pre = TexturePreprocessor()

    def test_illumination_normalization(self):
        # Create synthetic surface with strong diagonal lighting gradient / shadow
        x = np.linspace(0, 1, 256)
        y = np.linspace(0, 1, 256)
        xx, yy = np.meshgrid(x, y)
        
        # Micro texture (high frequency grain)
        np.random.seed(42)
        texture = np.random.normal(128, 15, (256, 256)).astype(np.float32)
        
        # Heavy shadow gradient
        shadow = (xx * 100 + yy * 80).astype(np.float32)
        synthetic_surface = np.clip(texture + shadow, 0, 255).astype(np.uint8)

        # Normalize
        enhanced = self.pre.normalize_illumination(synthetic_surface)
        
        self.assertEqual(enhanced.shape, (256, 256))
        self.assertEqual(enhanced.dtype, np.uint8)
        
        # Mean across left half vs right half should now be balanced
        left_mean = np.mean(enhanced[:, :128])
        right_mean = np.mean(enhanced[:, 128:])
        diff = abs(left_mean - right_mean)
        
        # Before normalization the gradient difference is large, after it should be very small
        orig_diff = abs(np.mean(synthetic_surface[:, :128]) - np.mean(synthetic_surface[:, 128:]))
        self.assertLess(diff, orig_diff * 0.3)


if __name__ == "__main__":
    unittest.main()
