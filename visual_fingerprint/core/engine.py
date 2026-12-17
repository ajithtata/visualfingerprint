"""
Unified Visual Fingerprint Engine.

Coordinates boundary detection, illumination normalization, PUF feature extraction,
deterministic code generation, database storage, and full/fragment matching.
"""

from typing import Dict, Any, Optional, Tuple
import numpy as np
import cv2

from visual_fingerprint.core.boundary_detector import BoundaryDetector
from visual_fingerprint.core.preprocessor import TexturePreprocessor
from visual_fingerprint.core.texture_puf import TexturePUFExtractor
from visual_fingerprint.core.fingerprint import VisualFingerprint
from visual_fingerprint.core.matcher import FingerprintMatcher
from visual_fingerprint.storage.database import FingerprintDatabase


class VisualFingerprintEngine:
    """Unified engine for surface visual fingerprinting and fragment identification."""

    def __init__(
        self,
        db_path: str = "fingerprints.db",
        canonical_size: int = 512,
        grid_divisions: int = 16,
        max_keypoints: int = 1200
    ):
        self.canonical_size = canonical_size
        self.detector = BoundaryDetector(canonical_size=canonical_size)
        self.preprocessor = TexturePreprocessor()
        self.extractor = TexturePUFExtractor(
            grid_divisions=grid_divisions,
            max_keypoints=max_keypoints
        )
        self.db = FingerprintDatabase(db_path=db_path)
        self.matcher = FingerprintMatcher(database=self.db)

    def register(
        self,
        image: np.ndarray,
        name: str = "Surface Sample",
        detection_mode: str = "auto",
        explicit_corners: Optional[np.ndarray] = None,
        prefix: str = "VF"
    ) -> Dict[str, Any]:
        """
        Registers a new marked surface area into the database.
        
        Args:
            image: Input image (BGR or Gray).
            name: User-friendly name or label.
            detection_mode: 'auto', 'aruco', 'rectangle', or 'direct'.
            explicit_corners: Optional (4, 2) array of corner coordinates.
            prefix: Prefix for fingerprint code (default: 'VF').
            
        Returns:
            Dict containing registration info, code, keypoint count, and visual previews.
        """
        # 1. Detect marked boundary and rectify perspective
        warped, corners, b_meta = self.detector.rectify(
            image,
            pts=explicit_corners,
            detection_mode=detection_mode
        )

        # 2. Illumination and shadow normalization
        enhanced = self.preprocessor.normalize_illumination(warped)

        # 3. Extract dense spatial grid features and localized invariant keypoints
        features = self.extractor.extract_all(enhanced)

        # 4. Generate deterministic visual fingerprint code
        fp_data = VisualFingerprint.generate_fingerprint_data(features, prefix=prefix)
        code = fp_data["code"]

        # 5. Store in persistent database
        db_id = self.db.register_fingerprint(
            code=code,
            name=name,
            hex_hash=fp_data["hex_hash"],
            binary_hash=fp_data["binary_hash"],
            descriptors=features["descriptors"],
            keypoints_meta=features["keypoints"],
            canonical_image=enhanced
        )

        # 6. Prepare visualization
        boundary_vis = None
        if corners is not None and b_meta.get("method") not in ("direct", "center_fallback"):
            boundary_vis = self.detector.draw_boundary_visualization(image, corners)

        return {
            "status": "success",
            "db_id": db_id,
            "code": code,
            "name": name,
            "hex_hash": fp_data["hex_hash"],
            "num_keypoints": features["num_keypoints"],
            "detection_method": b_meta["method"],
            "canonical_image": enhanced,
            "boundary_visualization": boundary_vis,
            "warped_original": warped
        }

    def scan(
        self,
        image: np.ndarray,
        detection_mode: str = "auto",
        is_fragment: bool = False
    ) -> Dict[str, Any]:
        """
        Scans an image to identify its visual fingerprint code.
        Can be a full area scan or a broken/cut piece of a surface.
        """
        # If explicitly marked as fragment or detection fails, use fragment matching
        if is_fragment:
            return self.scan_piece(image)

        # Attempt full boundary detection first
        warped, corners, b_meta = self.detector.rectify(image, detection_mode=detection_mode)
        
        # If corners detected cleanly (aruco or rectangle), try full area match
        if b_meta["method"] in (
            "aruco",
            "rectangle",
            "manual",
            "direct"
        ):
            enhanced = self.preprocessor.normalize_illumination(warped)
            features = self.extractor.extract_all(enhanced)
            fp_data = VisualFingerprint.generate_fingerprint_data(features)

            # Match against database
            match = self.matcher.match_full_scan(
                query_binary_hash=fp_data["binary_hash"],
                query_descriptors=features["descriptors"],
                query_kps_meta=features["keypoints"]
            )

            if match is not None:
                vis = self.matcher.draw_match_visualization(warped, match)
                return {
                    "matched": True,
                    "code": match["code"],
                    "name": match["name"],
                    "confidence": match["confidence"],
                    "inliers": match["inliers"],
                    "hash_similarity": match["hash_similarity"],
                    "is_fragment": False,
                    "canonical_image": enhanced,
                    "visualization": vis
                }

        # If full match did not find a match or no fiducials found, try fragment matching
        fragment_result = self.scan_piece(image)
        if fragment_result["matched"]:
            return fragment_result

        # If not in database, return calculated fingerprint for this scan
        enhanced = self.preprocessor.normalize_illumination(warped)
        features = self.extractor.extract_all(enhanced)
        fp_data = VisualFingerprint.generate_fingerprint_data(features)
        
        return {
            "matched": False,
            "candidate_code": fp_data["code"],
            "hex_hash": fp_data["hex_hash"],
            "num_keypoints": features["num_keypoints"],
            "detection_method": b_meta["method"],
            "canonical_image": enhanced,
            "message": "No matching registered fingerprint found in database."
        }

    def scan_piece(self, piece_image: np.ndarray) -> Dict[str, Any]:
        """
        Identifies the visual fingerprint code of an arbitrary cut, torn, or broken piece.
        """
        # Enhance piece texture
        enhanced = self.preprocessor.normalize_illumination(piece_image)
        
        # Extract invariant keypoints
        kps_meta, descs = self.extractor.extract_sift_keypoints(enhanced)
        
        if len(descs) < 5:
            return {
                "matched": False,
                "message": "Insufficient texture or keypoints detected on this piece."
            }

        match = self.matcher.match_fragment(
            fragment_descriptors=descs,
            fragment_kps_meta=kps_meta,
            fragment_shape=piece_image.shape[:2]
        )

        if match is not None:
            vis = self.matcher.draw_match_visualization(piece_image, match)
            return {
                "matched": True,
                "code": match["code"],
                "name": match["name"],
                "confidence": match["confidence"],
                "inliers": match["inliers"],
                "inlier_ratio": match["inlier_ratio"],
                "is_fragment": True,
                "projected_polygon": match.get("projected_polygon"),
                "visualization": vis
            }

        return {
            "matched": False,
            "num_keypoints": len(kps_meta),
            "message": "Piece did not match any registered surface above confidence threshold."
        }
