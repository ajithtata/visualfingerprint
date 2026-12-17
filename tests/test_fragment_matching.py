"""
Tests for Surface Fragment and Broken Piece Matching.

Directly validates the requirement:
"Even if I break that area into multiple pieces every piece should have the same code."
"""

import unittest
import os
import shutil
import tempfile
import numpy as np
import cv2

from visual_fingerprint.core.engine import VisualFingerprintEngine


def create_synthetic_textured_surface(size: int = 512, seed: int = 42) -> np.ndarray:
    """
    Creates a realistic synthetic physical surface texture (fibers, grain, micro-dots)
    with ample localized features across all regions.
    """
    np.random.seed(seed)
    # Base multi-scale texture
    base = np.zeros((size, size), dtype=np.float32)
    for scale in [4, 8, 16, 32]:
        noise = np.random.randn(size // scale, size // scale).astype(np.float32)
        upscaled = cv2.resize(noise, (size, size), interpolation=cv2.INTER_CUBIC)
        base += upscaled * scale

    # Normalize base
    base = (base - np.min(base)) / (np.max(base) - np.min(base)) * 200 + 30
    surface = base.astype(np.uint8)

    # Add random micro-speckles / fibers (features)
    for _ in range(300):
        x = np.random.randint(20, size - 20)
        y = np.random.randint(20, size - 20)
        radius = np.random.randint(2, 5)
        color = int(np.random.choice([20, 240]))
        cv2.circle(surface, (x, y), radius, color, -1)
        
    for _ in range(150):
        x1 = np.random.randint(10, size - 10)
        y1 = np.random.randint(10, size - 10)
        x2 = x1 + np.random.randint(-15, 15)
        y2 = y1 + np.random.randint(-15, 15)
        cv2.line(surface, (x1, y1), (x2, y2), 50, 1)

    return surface


class TestFragmentMatching(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.temp_dir, "test_fingerprints.db")
        self.engine = VisualFingerprintEngine(db_path=self.db_path, canonical_size=512)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_broken_pieces_have_same_code(self):
        # 1. Create a synthetic surface
        surface = create_synthetic_textured_surface(size=512, seed=99)

        # 2. Register the surface
        reg_result = self.engine.register(
            surface,
            name="Master Test Surface",
            detection_mode="direct"
        )
        master_code = reg_result["code"]
        self.assertTrue(master_code.startswith("VF-"))
        self.assertGreater(reg_result["num_keypoints"], 50)

        # 3. Break the area into 4 pieces (quadrants, each 25% of area)
        h, w = surface.shape[:2]
        mid_y, mid_x = h // 2, w // 2
        pieces = {
            "Top-Left Piece": surface[0:mid_y, 0:mid_x],
            "Top-Right Piece": surface[0:mid_y, mid_x:w],
            "Bottom-Left Piece": surface[mid_y:h, 0:mid_x],
            "Bottom-Right Piece": surface[mid_y:h, mid_x:w]
        }

        # 4. Scan each piece independently and verify it outputs the EXACT same master code!
        for piece_name, piece_img in pieces.items():
            result = self.engine.scan_piece(piece_img)
            self.assertTrue(
                result["matched"],
                f"Failed to match {piece_name}: {result.get('message')}"
            )
            self.assertEqual(
                result["code"],
                master_code,
                f"Piece {piece_name} returned code {result['code']}, expected {master_code}"
            )
            self.assertGreater(result["inliers"], 5)
            self.assertGreater(result["confidence"], 0.5)

    def test_rescanning_same_surface_reproduces_same_code(self):
        surface = create_synthetic_textured_surface(size=512, seed=77)
        reg_result = self.engine.register(surface, name="Rescan Sample", detection_mode="direct")
        master_code = reg_result["code"]

        # Rescan with simulated mobile lighting shift and slight noise
        noisy = cv2.GaussianBlur(surface, (3, 3), 0)
        noisy = np.clip(noisy.astype(np.float32) * 1.1 + 10, 0, 255).astype(np.uint8)

        scan_result = self.engine.scan(noisy, detection_mode="direct")
        self.assertTrue(scan_result["matched"])
        self.assertEqual(scan_result["code"], master_code)


if __name__ == "__main__":
    unittest.main()
