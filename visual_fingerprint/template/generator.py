"""
Printable Marker Template and Tag Generator.

Generates printable framing templates with 4-corner ArUco fiducials or alignment borders
that users can print on paper or transparency sheets and place on any surface.
"""

from typing import Tuple, Optional
import numpy as np
import cv2


class TemplateGenerator:
    """Generates printable templates and marking frames for surface visual fingerprinting."""

    @staticmethod
    def generate_aruco_framing_template(
        output_size: int = 1200,
        marker_size: int = 160,
        margin: int = 80,
        window_margin: int = 40,
        aruco_dict_type: int = cv2.aruco.DICT_4X4_50
    ) -> np.ndarray:
        """
        Generates a high-resolution framing template with 4 ArUco markers:
          - Top-Left: ID 0
          - Top-Right: ID 1
          - Bottom-Right: ID 2
          - Bottom-Left: ID 3
          - Central marked area with dashed bounding rectangle and crosshairs.
          
        Users can print this sheet, cut out the central window, and place it
        over any surface to scan its micro-texture!
        """
        # Create white canvas (output_size x output_size)
        template = np.ones((output_size, output_size, 3), dtype=np.uint8) * 255
        aruco_dict = cv2.aruco.getPredefinedDictionary(aruco_dict_type)

        def draw_marker(marker_id: int, size: int) -> np.ndarray:
            if hasattr(cv2.aruco, "generateImageMarker"):
                m = cv2.aruco.generateImageMarker(aruco_dict, marker_id, size)
            else:
                m = cv2.aruco.drawMarker(aruco_dict, marker_id, size)
            return cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)

        # 4 Corner positions:
        # TL (ID 0)
        m0 = draw_marker(0, marker_size)
        template[margin : margin + marker_size, margin : margin + marker_size] = m0

        # TR (ID 1)
        m1 = draw_marker(1, marker_size)
        template[margin : margin + marker_size, output_size - margin - marker_size : output_size - margin] = m1

        # BR (ID 2)
        m2 = draw_marker(2, marker_size)
        template[output_size - margin - marker_size : output_size - margin, output_size - margin - marker_size : output_size - margin] = m2

        # BL (ID 3)
        m3 = draw_marker(3, marker_size)
        template[output_size - margin - marker_size : output_size - margin, margin : margin + marker_size] = m3

        # Inner window coordinates
        win_left = margin + marker_size + window_margin
        win_top = margin + marker_size + window_margin
        win_right = output_size - margin - marker_size - window_margin
        win_bottom = output_size - margin - marker_size - window_margin

        # Draw framing box around the marked area
        cv2.rectangle(template, (win_left, win_top), (win_right, win_bottom), (0, 0, 0), 3)

        # Draw corner crosshairs
        ch_len = 30
        for x, y in [(win_left, win_top), (win_right, win_top), (win_right, win_bottom), (win_left, win_bottom)]:
            cv2.line(template, (x - ch_len, y), (x + ch_len, y), (0, 150, 0), 2)
            cv2.line(template, (x, y - ch_len), (x, y + ch_len), (0, 150, 0), 2)

        # Draw title & instructions
        title = "VISUAL FINGERPRINT SURFACE FRAME"
        cv2.putText(template, title, (output_size // 2 - 280, margin - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (40, 40, 40), 2)
                    
        sub = "Cut out center or place transparent frame over marked surface"
        cv2.putText(template, sub, (output_size // 2 - 320, output_size - margin + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 100, 100), 2)

        return template

    @staticmethod
    def generate_corner_dots_template(
        output_size: int = 800,
        dot_radius: int = 18,
        margin: int = 100
    ) -> np.ndarray:
        """
        Generates a clean template with 4 high-contrast circular corner marks.
        """
        template = np.ones((output_size, output_size, 3), dtype=np.uint8) * 255
        corners = [
            (margin, margin),
            (output_size - margin, margin),
            (output_size - margin, output_size - margin),
            (margin, output_size - margin)
        ]
        
        # Draw concentric bullseye corner dots
        for x, y in corners:
            cv2.circle(template, (x, y), dot_radius, (0, 0, 0), -1)
            cv2.circle(template, (x, y), dot_radius + 8, (0, 0, 0), 2)

        # Draw light boundary rectangle
        cv2.rectangle(template, (margin, margin), (output_size - margin, output_size - margin), (200, 200, 200), 1)
        return template

    @staticmethod
    def save_template(template: np.ndarray, output_path: str) -> str:
        """Saves generated template to PNG image file."""
        cv2.imwrite(output_path, template)
        return output_path
