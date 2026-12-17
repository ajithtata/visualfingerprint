"""
Fingerprint Database and Local Persistent Store.

Stores registered surface fingerprints, canonical images, feature descriptors,
and metadata using SQLite.
"""

from typing import List, Dict, Any, Optional
import sqlite3
import json
import datetime
import io
import numpy as np
import cv2


class FingerprintDatabase:
    """SQLite-backed database for visual fingerprints and micro-texture descriptors."""

    def __init__(self, db_path: str = "fingerprints.db"):
        self.db_path = db_path
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS fingerprints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    code TEXT UNIQUE NOT NULL,
                    name TEXT,
                    hex_hash TEXT NOT NULL,
                    binary_hash BLOB NOT NULL,
                    descriptors BLOB NOT NULL,
                    descriptors_shape TEXT NOT NULL,
                    keypoints_json TEXT NOT NULL,
                    num_keypoints INTEGER NOT NULL,
                    thumbnail_png BLOB,
                    canonical_png BLOB,
                    created_at TEXT NOT NULL
                )
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_fp_code ON fingerprints(code)")
            conn.commit()

    def register_fingerprint(
        self,
        code: str,
        name: str,
        hex_hash: str,
        binary_hash: np.ndarray,
        descriptors: np.ndarray,
        keypoints_meta: List[Dict[str, Any]],
        canonical_image: Optional[np.ndarray] = None,
        thumbnail_size: int = 128
    ) -> int:
        """
        Registers a new surface visual fingerprint.
        """
        now = datetime.datetime.now().isoformat()
        b_hash_bytes = binary_hash.tobytes()
        desc_bytes = descriptors.astype(np.float32).tobytes()
        desc_shape = json.dumps(list(descriptors.shape))
        kp_json = json.dumps(keypoints_meta)
        
        canonical_png = None
        thumbnail_png = None
        if canonical_image is not None:
            _, c_buf = cv2.imencode(".png", canonical_image)
            canonical_png = c_buf.tobytes()
            
            thumb = cv2.resize(canonical_image, (thumbnail_size, thumbnail_size), interpolation=cv2.INTER_AREA)
            _, t_buf = cv2.imencode(".png", thumb)
            thumbnail_png = t_buf.tobytes()

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO fingerprints (
                    code, name, hex_hash, binary_hash, descriptors,
                    descriptors_shape, keypoints_json, num_keypoints,
                    thumbnail_png, canonical_png, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                code, name, hex_hash, b_hash_bytes, desc_bytes,
                desc_shape, kp_json, len(keypoints_meta),
                thumbnail_png, canonical_png, now
            ))
            conn.commit()
            return cursor.lastrowid

    def list_fingerprints(self) -> List[Dict[str, Any]]:
        """Lists all registered visual fingerprints with metadata."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, code, name, hex_hash, num_keypoints, created_at
                FROM fingerprints ORDER BY id DESC
            """)
            rows = cursor.fetchall()
            return [dict(r) for r in rows]

    def get_fingerprint_by_code(self, code: str) -> Optional[Dict[str, Any]]:
        """Retrieves complete fingerprint record including descriptors and canonical image."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM fingerprints WHERE code = ?", (code,))
            row = cursor.fetchone()
            if not row:
                return None
            return self._row_to_record(row)

    def get_all_records(self) -> List[Dict[str, Any]]:
        """Retrieves all fingerprint records for matching."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM fingerprints")
            rows = cursor.fetchall()
            return [self._row_to_record(r) for r in rows]

    def delete_fingerprint(self, code: str) -> bool:
        """Deletes a fingerprint record by its code."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM fingerprints WHERE code = ?", (code,))
            conn.commit()
            return cursor.rowcount > 0

    def _row_to_record(self, row: sqlite3.Row) -> Dict[str, Any]:
        """Converts an SQLite row to a Python dictionary with deserialized NumPy arrays."""
        d = dict(row)
        
        # Deserialise binary hash
        d["binary_hash"] = np.frombuffer(d["binary_hash"], dtype=np.uint8)
        
        # Deserialise descriptors
        shape = tuple(json.loads(d["descriptors_shape"]))
        d["descriptors"] = np.frombuffer(d["descriptors"], dtype=np.float32).reshape(shape)
        
        # Deserialise keypoints
        d["keypoints_meta"] = json.loads(d["keypoints_json"])
        
        # Deserialise images if available
        if d.get("canonical_png"):
            buf = np.frombuffer(d["canonical_png"], dtype=np.uint8)
            d["canonical_image"] = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        else:
            d["canonical_image"] = None
            
        if d.get("thumbnail_png"):
            buf = np.frombuffer(d["thumbnail_png"], dtype=np.uint8)
            d["thumbnail_image"] = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        else:
            d["thumbnail_image"] = None

        return d
