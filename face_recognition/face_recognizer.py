"""
face_recognition_module/face_recognizer.py
===========================================
Face recognition using DeepFace (VGG-Face model by default).

Workflow:
  1. At startup, load all stored face embeddings from DB into memory.
  2. For each detected face, compute its embedding.
  3. Compare against stored embeddings using cosine distance.
  4. Return the best match if distance is below threshold.
"""

import os
import json
import logging
import numpy as np
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class RecognitionResult:
    """Result of a single recognition attempt."""
    recognized:   bool
    student_id:   Optional[int]
    rtu_roll_no:  Optional[str]
    full_name:    Optional[str]
    confidence:   float          # 0.0 → no match, 1.0 → perfect match
    distance:     float          # cosine distance (lower = better)


class FaceRecognizer:
    """
    DeepFace-based face recognizer with an in-memory embedding cache.

    Parameters
    ----------
    model_name  : DeepFace model ('VGG-Face', 'Facenet', 'ArcFace', …)
    threshold   : cosine distance cutoff; lower is stricter.
                  Recommended: VGG-Face ≈ 0.40, Facenet ≈ 0.40, ArcFace ≈ 0.68
    """

    DEFAULT_THRESHOLD: float = 0.47
    MODEL_NAME:        str   = "SFace"

    def __init__(
        self,
        model_name: str  = MODEL_NAME,
        threshold:  float = DEFAULT_THRESHOLD,
    ):
        self.model_name = model_name
        self.threshold  = threshold
        self._db: Dict[int, dict] = {}   # student_id → {meta, embeddings[]}

        # Lazy-import DeepFace so the rest of the app doesn't break if TF is absent
        try:
            from deepface import DeepFace
            self.DeepFace = DeepFace
            # Warm up the model
            logger.info(f"[FaceRecognizer] Loading model '{model_name}' …")
            self._warmup()
            logger.info("[FaceRecognizer] Model ready.")
        except ImportError:
            logger.warning(
                "[FaceRecognizer] deepface not installed — recognition disabled. "
                "Run: pip install deepface"
            )
            self.DeepFace = None

    # ── Public API ────────────────────────────────────────────────────────────

    def load_embeddings_from_db(self, app) -> int:
        """
        Load all face embeddings from the database into memory.
        Call once at startup (and after new student registration).

        Returns the number of students loaded.
        """
        from database.models import Student, FaceEmbedding

        self._db.clear()
        matrix_list = []
        labels_list = []

        with app.app_context():
            students = Student.query.filter_by(is_active=True).all()
            for student in students:
                embs = []
                for fe in student.face_embeddings:
                    try:
                        vec = np.array(json.loads(fe.embedding), dtype=np.float32)
                        embs.append(vec)
                        matrix_list.append(vec)
                        labels_list.append(student.id)
                    except Exception as e:
                        logger.warning(f"Bad embedding for student {student.rtu_roll_no}: {e}")

                if embs:
                    self._db[student.id] = {
                        "rtu_roll_no": student.rtu_roll_no,
                        "full_name":   student.full_name,
                        "embeddings":  embs,
                    }

        self._build_matrix(matrix_list, labels_list)
        logger.info(f"[FaceRecognizer] Loaded embeddings for {len(self._db)} students.")
        return len(self._db)

    def _build_matrix(self, matrix_list: List[np.ndarray], labels_list: List[int]):
        """Build the normalized matrix for instantaneous vectorized comparisons."""
        if not matrix_list:
            self._matrix = None
            self._matrix_labels = np.array([])
            return

        # Stack into (N, dims) matrix
        mat = np.vstack(matrix_list)
        # Pre-normalize the entire matrix so cosine distance is just a dot product
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        self._matrix = mat / np.where(norms == 0, 1e-10, norms)
        self._matrix_labels = np.array(labels_list)

    def register_face(self, face_img: np.ndarray) -> Optional[List[float]]:
        """
        Compute and return the embedding for a face image (BGR numpy array).
        Returns None if extraction fails.
        """
        if self.DeepFace is None:
            return None
        try:
            result = self.DeepFace.represent(
                img_path       = face_img,
                model_name     = self.model_name,
                enforce_detection = False,
            )
            if result:
                return result[0]["embedding"]
        except Exception as e:
            logger.error(f"[FaceRecognizer] Embedding extraction failed: {e}")
        return None

    def recognize(self, face_img: np.ndarray) -> RecognitionResult:
        """
        Recognize a face image against the in-memory embedding database using Vectorization.
        Returns a RecognitionResult.
        """
        no_match = RecognitionResult(
            recognized=False, student_id=None,
            rtu_roll_no=None, full_name=None,
            confidence=0.0, distance=1.0
        )

        if self.DeepFace is None or not self._db or getattr(self, '_matrix', None) is None:
            return no_match

        # Compute query embedding
        query_emb = self.register_face(face_img)
        if query_emb is None:
            return no_match

        query_vec = np.array(query_emb, dtype=np.float32)
        query_norm = query_vec / max(np.linalg.norm(query_vec), 1e-10)

        # ── HIGH-PERFORMANCE VECTORIZED COMPARISON ────────────────────────────
        # Computes cosine similarity against ALL 6,000+ students instantly.
        similarities = np.dot(self._matrix, query_norm)
        distances = 1.0 - similarities
        
        best_idx = np.argmin(distances)
        best_dist = float(distances[best_idx])
        best_student_id = int(self._matrix_labels[best_idx])

        info = self._db[best_student_id]
        
        if best_dist > self.threshold:
            # Still return no_match but with the closest distance we found for debugging
            return RecognitionResult(
                recognized=False, student_id=best_student_id,
                rtu_roll_no=info["rtu_roll_no"], full_name=info["full_name"],
                confidence=0.0, distance=round(best_dist, 6)
            )

        # ── PREMIUM NON-LINEAR CONFIDENCE SCALING ─────────────────────────────
        # Scales close matches to 90%-99.9% range, and marginal matches to 70%-90%
        ratio = best_dist / self.threshold
        if ratio <= 0.5:
            confidence = 0.999 - (ratio * 0.20)
        else:
            confidence = 0.90 - ((ratio - 0.5) * 2.0 * 0.20)
        
        confidence = max(0.70, min(0.999, confidence))

        return RecognitionResult(
            recognized  = True,
            student_id  = best_student_id,
            rtu_roll_no = info["rtu_roll_no"],
            full_name   = info["full_name"],
            confidence  = round(confidence, 4),
            distance    = round(best_dist, 6),
        )

    def add_to_cache(self, student_id: int, rtu_roll_no: str,
                     full_name: str, embedding: List[float]):
        """Add a single embedding to the in-memory cache and update the vectorized matrix."""
        vec = np.array(embedding, dtype=np.float32)
        if student_id in self._db:
            self._db[student_id]["embeddings"].append(vec)
        else:
            self._db[student_id] = {
                "rtu_roll_no": rtu_roll_no,
                "full_name":   full_name,
                "embeddings":  [vec],
            }
        
        # Rebuild the matrix to include the new embedding
        matrix_list = []
        labels_list = []
        for sid, info in self._db.items():
            for v in info["embeddings"]:
                matrix_list.append(v)
                labels_list.append(sid)
                
        self._build_matrix(matrix_list, labels_list)

    @property
    def registered_count(self) -> int:
        return len(self._db)

    # ── Internals ─────────────────────────────────────────────────────────────

    def _warmup(self):
        """Run one dummy inference to force model load (avoids first-request lag)."""
        try:
            dummy = np.zeros((112, 112, 3), dtype=np.uint8)
            self.DeepFace.represent(
                img_path          = dummy,
                model_name        = self.model_name,
                enforce_detection = False,
            )
        except Exception:
            pass   # warmup failures are non-fatal
