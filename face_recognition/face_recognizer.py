"""
face_recognition/face_recognizer.py
===========================================
Face recognition using ArcFace (via InsightFace) and Qdrant for fast vector search.
"""

import os
import json
import logging
import numpy as np
from typing import Optional, Dict, List
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class RecognitionResult:
    """Result of a single recognition attempt."""
    recognized:   bool
    student_id:   Optional[int]
    rtu_roll_no:  Optional[str]
    full_name:    Optional[str]
    confidence:   float
    distance:     float


class FaceRecognizer:
    """
    Enterprise ArcFace recognizer backed by a fast Qdrant vector database.
    """
    
    COLLECTION_NAME = "students"

    def __init__(self, threshold: float = 0.50):
        self.threshold = threshold
        self._db: Dict[int, dict] = {}
        
        self.qdrant = None
        self.app = None
        
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams
            self.qdrant = QdrantClient(":memory:")
            self.qdrant.recreate_collection(
                collection_name=self.COLLECTION_NAME,
                vectors_config=VectorParams(size=512, distance=Distance.COSINE),
            )
            logger.info("[FaceRecognizer] Qdrant local vector DB initialized.")
        except ImportError:
            logger.warning("[FaceRecognizer] qdrant-client not installed.")
            
        try:
            from insightface.app import FaceAnalysis
            # InsightFace requires 'detection' to be in allowed_modules
            self.app = FaceAnalysis(name='buffalo_l', allowed_modules=['detection', 'recognition'])
            self.app.prepare(ctx_id=-1, det_size=(640, 640))
            self.app.models['detection'].det_thresh = 0.30  # Lower threshold to catch distant/smaller faces
            logger.info("[FaceRecognizer] ArcFace model ready.")
        except ImportError:
            logger.warning("[FaceRecognizer] insightface not installed.")
        except Exception as e:
            import traceback
            logger.error(f"[FaceRecognizer] Failed to load ArcFace:\n{traceback.format_exc()}")

    def load_embeddings_from_db(self, app) -> int:
        """Load embeddings from SQLite into Qdrant."""
        from database.models import Student
        from qdrant_client.models import PointStruct

        self._db.clear()
        points = []
        point_id = 1

        if self.qdrant is None:
            return 0

        with app.app_context():
            students = Student.query.filter_by(is_active=True).all()
            for student in students:
                self._db[student.id] = {
                    "rtu_roll_no": student.rtu_roll_no,
                    "full_name": student.full_name
                }
                
                for fe in student.face_embeddings:
                    try:
                        vec = json.loads(fe.embedding)
                        points.append(PointStruct(
                            id=point_id,
                            vector=vec,
                            payload={"student_id": student.id}
                        ))
                        point_id += 1
                    except Exception as e:
                        logger.warning(f"Bad embedding for student {student.id}: {e}")

        if points:
            self.qdrant.upsert(
                collection_name=self.COLLECTION_NAME,
                points=points
            )
            
        logger.info(f"[FaceRecognizer] Loaded {len(points)} vectors into Qdrant for {len(self._db)} students.")
        return len(self._db)

    def register_face(self, img: np.ndarray, is_cropped: bool = False) -> Optional[List[float]]:
        """Extract embedding from a full image for registration."""
        if self.app is None:
            return None
        try:
            faces = self.app.get(img)
            if faces:
                return faces[0].embedding.tolist()
        except Exception as e:
            logger.error(f"[FaceRecognizer] Extraction failed: {e}")
        return None

    def recognize(self, frame: np.ndarray, matched_face) -> RecognitionResult:
        """Recognize a face using Qdrant vector search."""
        no_match = RecognitionResult(
            recognized=False, student_id=None,
            rtu_roll_no=None, full_name=None,
            confidence=0.0, distance=1.0
        )

        if self.qdrant is None or not self._db or self.app is None:
            return no_match

        try:
            from insightface.app.common import Face
            # Create Face object for InsightFace recognizer
            face_obj = Face(
                bbox=np.array([matched_face.x, matched_face.y, matched_face.x + matched_face.w, matched_face.y + matched_face.h]),
                kps=matched_face.kps
            )
            # Run recognition directly on the aligned full frame
            self.app.models['recognition'].get(frame, face_obj)
            query_emb = face_obj.normed_embedding.tolist()
        except Exception as e:
            logger.error(f"[FaceRecognizer] Recognition extraction failed: {e}")
            return no_match

        if not query_emb:
            return no_match

        # Query Qdrant for top 2 matches
        search_result = self.qdrant.query_points(
            collection_name=self.COLLECTION_NAME,
            query=query_emb,
            limit=2
        ).points

        if not search_result:
            return no_match

        best_match = search_result[0]
        # Qdrant Cosine distance score is between 0 and 1, where 1 is perfect match.
        # DeepFace used distance (0 is perfect). Let's convert score to distance.
        best_dist = 1.0 - best_match.score
        best_student_id = best_match.payload["student_id"]

        tolerance = max(self.threshold, 0.60)
        if best_dist > tolerance:
            return no_match

        # Margin check if second match exists and is from different student
        if len(search_result) > 1:
            second_match = search_result[1]
            if second_match.payload["student_id"] != best_student_id:
                second_dist = 1.0 - second_match.score
                if (second_dist - best_dist) < 0.04:
                    return no_match

        # Confidence scaling
        ratio = best_dist / self.threshold
        if ratio <= 0.4:
            confidence = 0.99 - (ratio * 0.10)
        else:
            confidence = 0.95 - ((ratio - 0.4) * 0.35)
        
        confidence = max(0.70, min(0.999, confidence))
        info = self._db[best_student_id]

        return RecognitionResult(
            recognized=True,
            student_id=best_student_id,
            rtu_roll_no=info["rtu_roll_no"],
            full_name=info["full_name"],
            confidence=round(confidence, 4),
            distance=round(best_dist, 6),
        )

    @property
    def registered_count(self) -> int:
        return len(self._db)
