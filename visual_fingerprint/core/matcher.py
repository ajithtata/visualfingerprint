"""
Surface Fingerprint and Fragment Matcher Module.

Performs robust matching of full scans (repeatable re-scans) and broken fragments/pieces
against registered visual fingerprints using FLANN/BFMatcher, Lowe's ratio test,
and RANSAC geometric homography verification.
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import cv2

from visual_fingerprint.core.fingerprint import VisualFingerprint
from visual_fingerprint.storage.database import FingerprintDatabase


class FingerprintMatcher:
    """Matches query images (full scans or broken pieces) to registered fingerprints."""

    def __init__(
        self,
        database: FingerprintDatabase,
        ratio_thresh: float = 0.75,
        min_inliers_full: int = 25,
        min_inliers_fragment: int = 12,
        hash_similarity_thresh: float = 0.78
    ):
        self.db = database
        self.ratio_thresh = ratio_thresh
        self.min_inliers_full = min_inliers_full
        self.min_inliers_fragment = min_inliers_fragment
        self.hash_similarity_thresh = hash_similarity_thresh
        
        # FLANN matcher for fast, scalable nearest-neighbor search
        # For SIFT (float descriptors): FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=1, trees=5)
        search_params = dict(checks=50)
        self.flann = cv2.FlannBasedMatcher(index_params, search_params)

    def match_full_scan(
        self,
        query_binary_hash: np.ndarray,
        query_descriptors: np.ndarray,
        query_kps_meta: List[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """
        Matches a full rectified scan against registered fingerprints.
        Uses perceptual hash similarity combined with keypoint verification.
        """
        records = self.db.get_all_records()
        if not records:
            return None

        best_match = None
        best_score = -1.0

        for rec in records:
            # 1. Perceptual hash similarity
            rec_hash = rec["binary_hash"]
            sim_score = VisualFingerprint.similarity_score(query_binary_hash, rec_hash)
            
            # 2. Keypoint RANSAC verification if descriptors are available
            inlier_count, inlier_ratio, H = self._compute_ransac_matches(
                query_descriptors,
                query_kps_meta,
                rec["descriptors"],
                rec["keypoints_meta"]
            )
            
            # Combined confidence score
            is_match = (
                sim_score >= self.hash_similarity_thresh or
                inlier_count >= self.min_inliers_full
            )
            
            confidence = (sim_score * 0.4) + min(1.0, inlier_count / 60.0) * 0.6
            
            if is_match and confidence > best_score:
                best_score = confidence
                best_match = {
                    "code": rec["code"],
                    "name": rec["name"],
                    "confidence": float(best_score),
                    "hash_similarity": float(sim_score),
                    "inliers": int(inlier_count),
                    "inlier_ratio": float(inlier_ratio),
                    "homography": H,
                    "record": rec,
                    "is_fragment": False
                }

        return best_match

    def match_fragment(
        self,
        fragment_descriptors: np.ndarray,
        fragment_kps_meta: List[Dict[str, Any]],
        fragment_shape: Tuple[int, int]
    ) -> Optional[Dict[str, Any]]:
        """
        Matches an arbitrary cut, torn, or broken piece against all registered surfaces.
        Even small pieces with only 15-20% of the surface area can be matched accurately
        via geometric RANSAC homography.
        """
        if len(fragment_descriptors) < self.min_inliers_fragment:
            return None

        records = self.db.get_all_records()
        if not records:
            return None

        best_match = None
        best_inliers = 0

        for rec in records:
            inlier_count, inlier_ratio, H = self._compute_ransac_matches(
                fragment_descriptors,
                fragment_kps_meta,
                rec["descriptors"],
                rec["keypoints_meta"]
            )
            
            if inlier_count >= self.min_inliers_fragment and inlier_count > best_inliers:
                best_inliers = inlier_count
                
                # Confidence scales with number of geometrically verified inliers
                confidence = min(0.99, 0.5 + (inlier_count / (self.min_inliers_fragment * 3)) * 0.5)
                
                # Compute bounding box of fragment projected onto master canonical image
                proj_poly = self._project_fragment_boundary(H, fragment_shape)
                
                best_match = {
                    "code": rec["code"],
                    "name": rec["name"],
                    "confidence": float(confidence),
                    "inliers": int(inlier_count),
                    "inlier_ratio": float(inlier_ratio),
                    "homography": H,
                    "projected_polygon": proj_poly,
                    "record": rec,
                    "is_fragment": True
                }

        return best_match

    def _compute_ransac_matches(
        self,
        query_descs: np.ndarray,
        query_kps_meta: List[Dict[str, Any]],
        target_descs: np.ndarray,
        target_kps_meta: List[Dict[str, Any]]
    ) -> Tuple[int, float, Optional[np.ndarray]]:
        """Computes Lowe's ratio test and RANSAC homography inliers."""
        if len(query_descs) < 4 or len(target_descs) < 4:
            return 0, 0.0, None

        try:
            matches = self.flann.knnMatch(query_descs, target_descs, k=2)
        except Exception:
            # Fallback to BFMatcher
            bf = cv2.BFMatcher()
            matches = bf.knnMatch(query_descs, target_descs, k=2)

        good_matches = []
        for m_tuple in matches:
            if len(m_tuple) == 2:
                m, n = m_tuple
                if m.distance < self.ratio_thresh * n.distance:
                    good_matches.append(m)

        if len(good_matches) < 4:
            return 0, 0.0, None

        src_pts = np.float32([query_kps_meta[m.queryIdx]["pt"] for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([target_kps_meta[m.trainIdx]["pt"] for m in good_matches]).reshape(-1, 1, 2)

        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        
        if mask is None or H is None:
            return 0, 0.0, None

        inliers = int(np.sum(mask))
        inlier_ratio = inliers / len(good_matches) if len(good_matches) > 0 else 0.0
        
        return inliers, inlier_ratio, H

    def _project_fragment_boundary(
        self,
        H: Optional[np.ndarray],
        fragment_shape: Tuple[int, int]
    ) -> Optional[np.ndarray]:
        """Projects the outer corners of the fragment into the master surface coordinate frame."""
        if H is None:
            return None
            
        fh, fw = fragment_shape[:2]
        corners = np.float32([
            [0, 0],
            [fw - 1, 0],
            [fw - 1, fh - 1],
            [0, fh - 1]
        ]).reshape(-1, 1, 2)
        
        try:
            proj = cv2.perspectiveTransform(corners, H)
            return proj.reshape(4, 2)
        except Exception:
            return None

    def draw_match_visualization(
        self,
        query_img: np.ndarray,
        match_result: Dict[str, Any]
    ) -> np.ndarray:
        """
        Creates a side-by-side visualization showing:
          - Left: Query image (piece or full scan)
          - Right: Master canonical surface with highlighted location of the piece.
        """
        rec = match_result["record"]
        master_img = rec.get("canonical_image")
        if master_img is None:
            return query_img

        if len(query_img.shape) == 2:
            q_color = cv2.cvtColor(query_img, cv2.COLOR_GRAY2BGR)
        else:
            q_color = query_img.copy()

        if len(master_img.shape) == 2:
            m_color = cv2.cvtColor(master_img, cv2.COLOR_GRAY2BGR)
        else:
            m_color = master_img.copy()

        # If it's a fragment with a projected polygon, draw it on the master image
        proj = match_result.get("projected_polygon")
        if proj is not None:
            pts_int = proj.astype(np.int32)
            # Semi-transparent overlay on master
            overlay = m_color.copy()
            cv2.fillPoly(overlay, [pts_int], (0, 255, 0))
            cv2.addWeighted(overlay, 0.35, m_color, 0.65, 0, m_color)
            cv2.polylines(m_color, [pts_int], isClosed=True, color=(0, 255, 0), thickness=3)
            # Label
            cx, cy = int(np.mean(pts_int[:, 0])), int(np.mean(pts_int[:, 1]))
            cv2.putText(m_color, "Piece Location", (max(10, cx - 60), max(20, cy)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Resize to same height for side-by-side display
        target_h = 450
        scale_q = target_h / q_color.shape[0]
        scale_m = target_h / m_color.shape[0]
        
        q_resized = cv2.resize(q_color, (int(q_color.shape[1] * scale_q), target_h))
        m_resized = cv2.resize(m_color, (int(m_color.shape[1] * scale_m), target_h))

        # Add headers
        cv2.putText(q_resized, "Scanned Query / Piece", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        header_text = f"Master ID: {match_result['code']} ({match_result['confidence']*100:.1f}%)"
        cv2.putText(m_resized, header_text, (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

        vis = np.hstack([q_resized, m_resized])
        return vis
