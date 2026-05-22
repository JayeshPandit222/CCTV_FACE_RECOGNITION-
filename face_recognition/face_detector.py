"""
face_recognition/face_detector.py
=========================================
OpenCV-based face detection with SCRFD (InsightFace).
Optimised for real-time CCTV processing with extremely high accuracy at distances.
"""

import cv2
import numpy as np
import logging
from dataclasses import dataclass
from typing import List

logger = logging.getLogger(__name__)

# ── Data class ────────────────────────────────────────────────────────────────

@dataclass
class DetectedFace:
    """One detected face in a frame."""
    x: int
    y: int
    w: int
    h: int
    confidence: float
    face_img: np.ndarray   # cropped/aligned face region
    kps: np.ndarray        # 5 facial landmarks


# ── Detector ──────────────────────────────────────────────────────────────────

class FaceDetector:
    """
    State-of-the-art SCRFD face detector using InsightFace.
    """

    def __init__(self, mode: str = "scrfd", min_face_size: int = 20):
        self.mode = mode
        self.min_face_size = min_face_size
        logger.info(f"[FaceDetector] Initialised in '{self.mode}' mode via InsightFace.")

        self.app = None
        try:
            from insightface.app import FaceAnalysis
            # 'buffalo_l' includes SCRFD detection
            self.app = FaceAnalysis(name='buffalo_l', allowed_modules=['detection'])
            self.app.prepare(ctx_id=-1, det_size=(640, 640))
            self.app.models['detection'].det_thresh = 0.30  # Lower threshold to catch distant/smaller faces
        except ImportError:
            logger.error("[FaceDetector] InsightFace not installed. Waiting for dependencies...")
        except Exception as e:
            logger.error(f"[FaceDetector] Failed to init SCRFD: {e}")

    def detect(self, frame: np.ndarray) -> List[DetectedFace]:
        """Detect faces in a BGR frame using SCRFD."""
        if self.app is None:
            return []

        try:
            faces = self.app.get(frame)
            detected = []
            
            for face in faces:
                bbox = face.bbox.astype(int)
                x1, y1, x2, y2 = bbox
                w, h = x2 - x1, y2 - y1
                conf = float(face.det_score)
                
                if w < self.min_face_size or h < self.min_face_size:
                    continue
                    
                # Extract landmarks for alignment later
                kps = face.kps
                
                # Add margin to the crop for better recognition
                margin = int(0.15 * min(w, h))
                crop_x1 = max(0, x1 - margin)
                crop_y1 = max(0, y1 - margin)
                crop_x2 = min(frame.shape[1], x2 + margin)
                crop_y2 = min(frame.shape[0], y2 + margin)

                face_img = frame[crop_y1:crop_y2, crop_x1:crop_x2]
                if face_img.size == 0:
                    continue

                detected.append(DetectedFace(
                    x=x1, y=y1, w=w, h=h,
                    confidence=conf,
                    face_img=face_img,
                    kps=kps
                ))
            return detected
        except Exception as e:
            import traceback
            print(f"[FaceDetector] Error during detection: {e}\n{traceback.format_exc()}")
            return []

    def draw(self, frame: np.ndarray, faces: List[DetectedFace]) -> np.ndarray:
        """Draw bounding boxes and landmarks on frame."""
        out = frame.copy()
        for f in faces:
            cv2.rectangle(out, (f.x, f.y), (f.x + f.w, f.y + f.h), (0, 255, 0), 2)
            label = f"SCRFD ({f.confidence:.0%})"
            cv2.putText(out, label, (f.x, f.y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            # Draw landmarks
            if hasattr(f, 'kps') and f.kps is not None:
                for kp in f.kps:
                    cv2.circle(out, (int(kp[0]), int(kp[1])), 2, (0, 0, 255), -1)
        return out

