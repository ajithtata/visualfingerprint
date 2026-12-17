"""
Boundary Detector and Perspective Rectification Module.

Locates the marked boundary of an area on any surface (using fiducial markers,
drawn borders, or corner dots) and performs subpixel perspective rectification
to yield a standardized canonical coordinate system.
"""

from typing import Tuple, Optional, List, Dict, Any
import numpy as np
import cv2


class BoundaryDetector:
    """Detects marked boundaries and rectifies perspective distortion."""

    def __init__(self, canonical_size: int = 512, aruco_dict_type: int = cv2.aruco.DICT_4X4_50):
        self.canonical_size = canonical_size
        self.aruco_dict_type = aruco_dict_type
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(aruco_dict_type)
        
        # In OpenCV 4.7+, cv2.aruco.ArucoDetector is preferred
        if hasattr(cv2.aruco, "ArucoDetector"):
            detector_params = cv2.aruco.DetectorParameters()
            detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            self.aruco_detector = cv2.aruco.ArucoDetector(self.aruco_dict, detector_params)
        else:
            self.aruco_detector = None

    def detect_aruco_corners(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Detect 4 ArUco markers surrounding the marked surface area.
        Expected markers:
          ID 0: Top-Left
          ID 1: Top-Right
          ID 2: Bottom-Right
          ID 3: Bottom-Left
        If IDs are not 0, 1, 2, 3, spatial sorting is applied.
        
        Returns:
            np.ndarray of shape (4, 2) representing [TL, TR, BR, BL] inner corners,
            or None if 4 markers are not found.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

        if self.aruco_detector is not None:
            corners, ids, _ = self.aruco_detector.detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(gray, self.aruco_dict)

        if ids is None or len(ids) < 4:
            return None

        ids = ids.flatten()
        
        # Check if IDs 0, 1, 2, 3 are present
        target_ids = [0, 1, 2, 3]
        if all(tid in ids for tid in target_ids):
            # For each marker, get the inner corner facing the marked area:
            # Marker 0 (TL): inner corner is bottom-right corner of marker 0 (idx 2)
            # Marker 1 (TR): inner corner is bottom-left corner of marker 1 (idx 3)
            # Marker 2 (BR): inner corner is top-left corner of marker 2 (idx 0)
            # Marker 3 (BL): inner corner is top-right corner of marker 3 (idx 1)
            inner_corner_map = {0: 2, 1: 3, 2: 0, 3: 1}
            center_map = {}
            for tid in target_ids:
                idx = np.where(ids == tid)[0][0]
                pts = corners[idx][0] # shape (4, 2)
                # Use the inner-facing corner of the marker
                center_map[tid] = pts[inner_corner_map[tid]]
                
            pts = np.array([center_map[0], center_map[1], center_map[2], center_map[3]], dtype=np.float32)
            return pts

        # Fallback: take centers of the first 4 detected markers and sort them spatially
        marker_centers = []
        for i in range(min(4, len(corners))):
            c = np.mean(corners[i][0], axis=0)
            marker_centers.append(c)
            
        pts = self.order_points(np.array(marker_centers, dtype=np.float32))
        return pts

    def detect_drawn_rectangle(self, image: np.ndarray, min_area_ratio: float = 0.05) -> Optional[np.ndarray]:
        """
        Detect a drawn rectangular border (drawn with marker/pen or printed box).
        
        Returns:
            np.ndarray of shape (4, 2) representing [TL, TR, BR, BL] or None.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        h, w = gray.shape
        total_area = h * w
        
        # Multi-scale adaptive thresholding for varied mobile lighting
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Test both adaptive thresholding and Otsu thresholding
        candidates = []
        
        thresh_methods = [
            cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 4),
            cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 6),
            cv2.Canny(blurred, 50, 150)
        ]
        
        for thresh in thresh_methods:
            contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < total_area * min_area_ratio or area > total_area * 0.98:
                    continue
                
                peri = cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
                
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    candidates.append((area, approx.reshape(4, 2)))
        
        if not candidates:
            return None
            
        # Choose the largest plausible candidate
        candidates.sort(key=lambda x: x[0], reverse=True)
        best_pts = candidates[0][1].astype(np.float32)
        return self.order_points(best_pts)

    def order_points(self, pts: np.ndarray) -> np.ndarray:
        """
        Orders 4 coordinates into:
          [Top-Left, Top-Right, Bottom-Right, Bottom-Left]
        """
        rect = np.zeros((4, 2), dtype=np.float32)
        
        # Sum of coords: TL has smallest sum, BR has largest sum
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]
        
        # Diff of coords (y - x): TR has smallest diff, BL has largest diff
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]
        
        return rect

    def rectify(
        self,
        image: np.ndarray,
        pts: Optional[np.ndarray] = None,
        detection_mode: str = "auto"
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
        """
        Finds boundary and rectifies the perspective to canonical_size x canonical_size.
        
        Args:
            image: Input image (BGR or Grayscale).
            pts: Optional explicit 4 corners (shape 4, 2).
            detection_mode: "auto", "aruco", "rectangle", or "direct".
            
        Returns:
            Tuple of:
              - warped: Rectified canonical image (canonical_size, canonical_size).
              - pts: (4, 2) corners in original image (or None if direct).
              - meta: Metadata dict (detection method, homography matrix, etc.).
        """
        meta: Dict[str, Any] = {"method": "none", "homography": None}
        
        if pts is not None:
            ordered_pts = self.order_points(np.array(pts, dtype=np.float32))
            meta["method"] = "manual"
        elif detection_mode == "direct":
            h, w = image.shape[:2]
            ordered_pts = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
            meta["method"] = "direct"
        else:
            ordered_pts = None
            if detection_mode in ("auto", "aruco"):
                ordered_pts = self.detect_aruco_corners(image)
                if ordered_pts is not None:
                    meta["method"] = "aruco"
                    
            if ordered_pts is None and detection_mode in ("auto", "rectangle"):
                ordered_pts = self.detect_drawn_rectangle(image)
                if ordered_pts is not None:
                    meta["method"] = "rectangle"

        if ordered_pts is None:
            # Fallback to center 80% square crop if nothing detected
            h, w = image.shape[:2]
            side = int(min(h, w) * 0.8)
            cx, cy = w // 2, h // 2
            half = side // 2
            ordered_pts = np.array([
                [cx - half, cy - half],
                [cx + half, cy - half],
                [cx + half, cy + half],
                [cx - half, cy + half]
            ], dtype=np.float32)
            meta["method"] = "center_fallback"

        # Canonical destination points: [TL, TR, BR, BL]
        dst = np.array([
            [0, 0],
            [self.canonical_size - 1, 0],
            [self.canonical_size - 1, self.canonical_size - 1],
            [0, self.canonical_size - 1]
        ], dtype=np.float32)

        # Compute Homography with subpixel precision
        H = cv2.getPerspectiveTransform(ordered_pts, dst)
        warped = cv2.warpPerspective(
            image,
            H,
            (self.canonical_size, self.canonical_size),
            flags=cv2.INTER_LANCZOS4
        )
        meta["homography"] = H
        meta["corners"] = ordered_pts

        return warped, ordered_pts, meta

    def draw_boundary_visualization(self, image: np.ndarray, pts: np.ndarray, label: str = "Area") -> np.ndarray:
        """Draws the detected boundary and corners on the original image for visual feedback."""
        vis = image.copy()
        pts_int = pts.astype(np.int32)
        
        # Draw polygon border
        cv2.polylines(vis, [pts_int], isClosed=True, color=(0, 255, 0), thickness=3)
        
        # Draw corner circles with colors:
        # TL = Red, TR = Green, BR = Blue, BL = Yellow
        colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255)]
        names = ["TL", "TR", "BR", "BL"]
        
        for i, (pt, col, name) in enumerate(zip(pts_int, colors, names)):
            cv2.circle(vis, tuple(pt), 7, col, -1)
            cv2.putText(vis, name, (pt[0] + 10, pt[1] + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
            
        return vis
