"""
Visual Fingerprint Generation and Perceptual Hashing Module.

Generates deterministic, formatted visual fingerprint codes (e.g., VF-XXXX-XXXX-XXXX-XXXX)
and robust perceptual binary hashes from normalized surface micro-texture.
"""

from typing import Dict, Any, Tuple
import hashlib
import numpy as np


class VisualFingerprint:
    """Generates deterministic visual fingerprint codes and perceptual hashes."""

    @staticmethod
    def compute_perceptual_hash(grid_features: np.ndarray, hash_size: int = 256) -> np.ndarray:
        """
        Computes a binary perceptual hash vector of length `hash_size` (bits).
        Uses rank-based median thresholding across the spatial grid cells,
        ensuring extreme stability against monotonic gain and global lighting shifts.
        """
        # Flatten spatial grid features
        flattened = grid_features.flatten()
        
        # Take or project to hash_size components
        if len(flattened) > hash_size:
            # Reshape into hash_size bins and take local means
            step = len(flattened) // hash_size
            pooled = np.array([
                np.mean(flattened[i * step : (i + 1) * step])
                for i in range(hash_size)
            ])
        else:
            pooled = flattened
            
        # Median thresholding creates invariant 0/1 bits
        median_val = np.median(pooled)
        binary_hash = (pooled > median_val).astype(np.uint8)
        return binary_hash

    @staticmethod
    def hash_to_hex(binary_hash: np.ndarray) -> str:
        """Packs a 1D binary array (0 and 1s) into a hexadecimal string."""
        # Pad to multiple of 8
        rem = len(binary_hash) % 8
        if rem != 0:
            binary_hash = np.pad(binary_hash, (0, 8 - rem))
            
        packed = np.packbits(binary_hash)
        return packed.tobytes().hex().upper()

    @staticmethod
    def format_code(hex_str: str, prefix: str = "VF", groups: int = 4, group_len: int = 4) -> str:
        """
        Formats a hex string into a human-readable visual fingerprint code:
        e.g., 'VF-7A4B-39C1-F82E-095D'
        """
        target_len = groups * group_len
        clean_hex = hex_str.replace("-", "").upper()
        
        # If shorter, repeat hash; if longer, take prefix
        if len(clean_hex) < target_len:
            clean_hex = (clean_hex * (target_len // len(clean_hex) + 1))
        truncated = clean_hex[:target_len]
        
        parts = [truncated[i : i + group_len] for i in range(0, target_len, group_len)]
        return f"{prefix}-" + "-".join(parts)

    @classmethod
    def generate_fingerprint_data(
        cls,
        extracted_features: Dict[str, Any],
        prefix: str = "VF"
    ) -> Dict[str, Any]:
        """
        Generates full fingerprint package:
          - binary_hash: (256,) uint8 array
          - hex_hash: Hex representation of the perceptual hash
          - code: Formatted human-readable visual fingerprint code
          - sha256_canonical: SHA256 signature of the binary hash
        """
        grid_feats = extracted_features["grid_features"]
        b_hash = cls.compute_perceptual_hash(grid_feats, hash_size=256)
        hex_hash = cls.hash_to_hex(b_hash)
        code = cls.format_code(hex_hash, prefix=prefix)
        sha256 = hashlib.sha256(b_hash.tobytes()).hexdigest().upper()

        return {
            "code": code,
            "hex_hash": hex_hash,
            "binary_hash": b_hash,
            "sha256": sha256,
            "num_keypoints": extracted_features.get("num_keypoints", 0)
        }

    @staticmethod
    def hamming_distance(hash1: np.ndarray, hash2: np.ndarray) -> int:
        """Computes bitwise Hamming distance between two binary hashes."""
        return int(np.count_nonzero(hash1 != hash2))

    @staticmethod
    def similarity_score(hash1: np.ndarray, hash2: np.ndarray) -> float:
        """Returns similarity percentage [0.0, 1.0] based on normalized Hamming distance."""
        if len(hash1) == 0 or len(hash2) == 0:
            return 0.0
        n = min(len(hash1), len(hash2))
        dist = np.count_nonzero(hash1[:n] != hash2[:n])
        return 1.0 - (dist / n)
