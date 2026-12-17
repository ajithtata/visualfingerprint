"""
Texture PUF (Physical Unclonable Function) Feature Extractor.

Extracts dense spatial grid descriptors (LBP, DCT, gradients) and invariant
keypoints (RootSIFT) from the normalized surface texture.
"""

from typing import Tuple, List, Dict, Any, Optional
import numpy as np
import cv2


class TexturePUFExtractor:
    """Extracts invariant multi-scale texture features and localized keypoints."""

    def __init__(
        self,
        grid_divisions: int = 16,
        max_keypoints: int = 1200,
        contrast_threshold: float = 0.02
    ):
        self.grid_divisions = grid_divisions
        self.max_keypoints = max_keypoints
        
        # SIFT with tuned contrast threshold for fine surface micro-texture
        self.sift = cv2.SIFT_create(
            nfeatures=max_keypoints,
            contrastThreshold=contrast_threshold,
            edgeThreshold=10,
            sigma=1.6
        )

    def extract_sift_keypoints(self, image: np.ndarray) -> Tuple[List[Dict[str, Any]], np.ndarray]:
        """
        Detects invariant keypoints and computes RootSIFT descriptors.
        
        RootSIFT:
          1. L1 normalize descriptor: d_norm = d / sum(|d|)
          2. Square-root: d_root = sqrt(d_norm)
          3. L2 normalize: d_final = d_root / norm(d_root)
          Significantly enhances matching accuracy across mobile camera angles.
        
        Returns:
            Tuple of:
              - keypoints_meta: list of dicts with (x, y, size, angle, response)
              - descriptors: np.ndarray of shape (N, 128) float32
        """
        kps, descs = self.sift.detectAndCompute(image, None)
        
        if descs is None or len(kps) == 0:
            return [], np.empty((0, 128), dtype=np.float32)

        # Convert to RootSIFT
        eps = 1e-7
        descs_l1 = descs / (np.sum(np.abs(descs), axis=1, keepdims=True) + eps)
        root_descs = np.sqrt(descs_l1)
        root_descs /= (np.linalg.norm(root_descs, axis=1, keepdims=True) + eps)

        kp_list = []
        for kp in kps:
            kp_list.append({
                "pt": (float(kp.pt[0]), float(kp.pt[1])),
                "size": float(kp.size),
                "angle": float(kp.angle),
                "response": float(kp.response)
            })

        return kp_list, root_descs.astype(np.float32)

    def compute_lbp(self, gray: np.ndarray) -> np.ndarray:
        """
        Computes 8-neighborhood Local Binary Patterns (LBP) efficiently with NumPy.
        Invariant to monotonic gray-scale transformations.
        """
        h, w = gray.shape
        padded = np.pad(gray, 1, mode='edge')
        center = gray.astype(np.int16)
        
        lbp = np.zeros((h, w), dtype=np.uint8)
        # 8 neighbors relative to center
        shifts = [
            (-1, -1, 0), (-1, 0, 1), (-1, 1, 2),
            (0, 1, 3), (1, 1, 4), (1, 0, 5),
            (1, -1, 6), (0, -1, 7)
        ]
        
        for dy, dx, bit in shifts:
            neighbor = padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w].astype(np.int16)
            lbp |= ((neighbor >= center).astype(np.uint8) << bit)
            
        return lbp

    def extract_spatial_grid_descriptors(self, texture: np.ndarray) -> np.ndarray:
        """
        Divides the surface into a grid of blocks (e.g. 16x16 = 256 cells)
        and computes DCT + LBP summary statistics for each cell.
        
        Returns:
            np.ndarray of shape (grid_divisions, grid_divisions, descriptor_dim)
        """
        h, w = texture.shape
        cell_h = h // self.grid_divisions
        cell_w = w // self.grid_divisions
        
        lbp_img = self.compute_lbp(texture)
        
        descriptors = []
        for r in range(self.grid_divisions):
            row_descs = []
            for c in range(self.grid_divisions):
                y1 = r * cell_h
                y2 = (r + 1) * cell_h if r < self.grid_divisions - 1 else h
                x1 = c * cell_w
                x2 = (c + 1) * cell_w if c < self.grid_divisions - 1 else w
                
                cell_tex = texture[y1:y2, x1:x2].astype(np.float32)
                cell_lbp = lbp_img[y1:y2, x1:x2]
                
                # 1. 2D DCT low frequencies
                dct_block = cv2.dct(cell_tex)
                # Take top-left 4x4 low/mid-frequency DCT coefficients
                dct_feats = dct_block[:4, :4].flatten()
                
                # 2. LBP histogram (16 bins)
                hist, _ = np.histogram(cell_lbp, bins=16, range=(0, 256), density=True)
                
                # 3. Mean, std, and gradient energy
                mean_val = np.mean(cell_tex)
                std_val = np.std(cell_tex)
                
                cell_feature = np.concatenate([dct_feats, hist, [mean_val, std_val]])
                row_descs.append(cell_feature)
            descriptors.append(row_descs)
            
        return np.array(descriptors, dtype=np.float32)

    def extract_all(self, normalized_surface: np.ndarray) -> Dict[str, Any]:
        """
        Extracts both global spatial grid descriptors and localized keypoints.
        """
        kp_meta, descriptors = self.extract_sift_keypoints(normalized_surface)
        grid_features = self.extract_spatial_grid_descriptors(normalized_surface)
        
        return {
            "keypoints": kp_meta,
            "descriptors": descriptors,
            "grid_features": grid_features,
            "num_keypoints": len(kp_meta)
        }
