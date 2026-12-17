"""
Tests for Boundary Detector and Perspective Rectification.
"""

import unittest
import numpy as np
import cv2

############################
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
############################

from visual_fingerprint.core.boundary_detector import BoundaryDetector
from visual_fingerprint.template.generator import TemplateGenerator


class TestBoundaryDetector(unittest.TestCase):
    def setUp(self):
        self.detector = BoundaryDetector(canonical_size=512)

    def test_order_points(self):
        # Coordinates in shuffled order
        pts = np.array([
            [300, 300],  # BR
            [50, 50],    # TL
            [50, 300],   # BL
            [300, 50]    # TR
        ], dtype=np.float32)
        
        ordered = self.detector.order_points(pts)
        np.testing.assert_allclose(ordered[0], [50, 50])    # TL
        np.testing.assert_allclose(ordered[1], [300, 50])   # TR
        np.testing.assert_allclose(ordered[2], [300, 300])  # BR
        np.testing.assert_allclose(ordered[3], [50, 300])   # BL

    def test_aruco_detection_and_rectify(self):
        # Generate clean template with 4 ArUco markers
        template = TemplateGenerator.generate_aruco_framing_template(output_size=1000)
        
        # Warp with perspective tilt to simulate mobile camera shot
        h, w = template.shape[:2]
        src_corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst_corners = np.float32([[40, 50], [w - 60, 20], [w - 30, h - 80], [20, h - 40]])
        H = cv2.getPerspectiveTransform(src_corners, dst_corners)
        tilted = cv2.warpPerspective(template, H, (w, h))

        # Test detection and rectification
        warped, corners, meta = self.detector.rectify(tilted, detection_mode="aruco")
        
        self.assertEqual(meta["method"], "aruco")
        self.assertIsNotNone(corners)
        self.assertEqual(warped.shape, (512, 512, 3))


if __name__ == "__main__":
    unittest.main()
