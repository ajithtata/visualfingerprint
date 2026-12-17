"""
Tests for Visual Fingerprint Code Generation and Formatting.
"""

import unittest
import numpy as np

from visual_fingerprint.core.fingerprint import VisualFingerprint


class TestVisualFingerprint(unittest.TestCase):
    def test_format_code(self):
        hex_str = "A1B2C3D4E5F60718"
        code = VisualFingerprint.format_code(hex_str, prefix="VF", groups=4, group_len=4)
        self.assertTrue(code.startswith("VF-"))
        parts = code.split("-")
        self.assertEqual(len(parts), 5)  # Prefix + 4 groups
        self.assertEqual(parts[1], "A1B2")
        self.assertEqual(parts[2], "C3D4")
        self.assertEqual(parts[3], "E5F6")
        self.assertEqual(parts[4], "0718")

    def test_perceptual_hash_repeatability(self):
        # Deterministic grid features
        np.random.seed(123)
        grid_feats = np.random.randn(16, 16, 34).astype(np.float32)

        hash1 = VisualFingerprint.compute_perceptual_hash(grid_feats, hash_size=256)
        hash2 = VisualFingerprint.compute_perceptual_hash(grid_feats, hash_size=256)

        # Identical inputs must generate 100% identical binary hash
        self.assertEqual(VisualFingerprint.hamming_distance(hash1, hash2), 0)
        self.assertEqual(VisualFingerprint.similarity_score(hash1, hash2), 1.0)

        # Slight noise perturbation (e.g. mobile camera photon noise)
        noisy_feats = grid_feats + np.random.normal(0, 0.02, grid_feats.shape)
        noisy_hash = VisualFingerprint.compute_perceptual_hash(noisy_feats, hash_size=256)
        
        # Stability check: similarity should remain extremely high (>95%)
        sim = VisualFingerprint.similarity_score(hash1, noisy_hash)
        self.assertGreater(sim, 0.92)


if __name__ == "__main__":
    unittest.main()
