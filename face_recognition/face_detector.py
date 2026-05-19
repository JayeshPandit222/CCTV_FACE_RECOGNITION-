"""
face_recognition_module/face_detector.py
=========================================
OpenCV-based face detection with multiple cascade/DNN options.
Optimised for real-time CCTV processing with frame-skipping.
"""

import cv2
import numpy as np
import os
from dataclasses import dataclass
from typing import List, Tuple, Optional


# ── Data class ────────────────────────────────────────────────────────────────

@dataclass
class DetectedFace:
    """One detected face in a frame."""
    x: int
    y: int
    w: int
    h: int
    confidence: float
    face_img: np.ndarray   # cropped face region


# ── Detector ──────────────────────────────────────────────────────────────────

class FaceDetector:
    """
    Multi-mode face detector using DeepFace for advanced, multi-face crowd detection.
    Defaulting to 'retinaface' which is State-of-the-Art for detecting many faces at once in classrooms.
    """

    def __init__(self, mode: str = "retinaface", min_face_size: int = 20):
        self.mode = mode
        self.min_face_size = min_face_size
        print(f"[FaceDetector] Initialised in '{self.mode}' mode. (Optimized for multiple faces)")

        # Warm up deepface detector
        try:
            from deepface import DeepFace
            self.DeepFace = DeepFace
            # Dummy run
            dummy = np.zeros((112, 112, 3), dtype=np.uint8)
            self.DeepFace.extract_faces(dummy, detector_backend=self.mode, enforce_detection=False)
        except Exception as e:
            print(f"[FaceDetector] Warning: Could not warmup {self.mode}: {e}")
            self.DeepFace = None

    def detect(self, frame: np.ndarray) -> List[DetectedFace]:
        """Detect faces in a BGR frame; return list of DetectedFace objects."""
        if self.DeepFace is None:
            return []

        try:
            # extract_faces handles multiple faces perfectly
            res = self.DeepFace.extract_faces(
                img_path=frame, 
                detector_backend=self.mode, 
                enforce_detection=False
            )
            
            faces = []
            for face_obj in res:
                conf = face_obj.get("confidence", 0)
                if conf == 0:
                    continue  # enforce_detection=False returns confidence 0 if no face is found
                    
                area = face_obj["facial_area"]
                x, y, w, h = area["x"], area["y"], area["w"], area["h"]
                
                # Filter out tiny false positives
                if w < self.min_face_size or h < self.min_face_size:
                    continue
                    
                # Add margin to the crop for better recognition
                margin = int(0.15 * min(w, h))
                x1 = max(0, x - margin)
                y1 = max(0, y - margin)
                x2 = min(frame.shape[1], x + w + margin)
                y2 = min(frame.shape[0], y + h + margin)

                face_img = frame[y1:y2, x1:x2]
                if face_img.size == 0:
                    continue

                faces.append(DetectedFace(
                    x=x, y=y, w=w, h=h,
                    confidence=conf,
                    face_img=face_img,
                ))
            return faces
        except Exception as e:
            # Usually happens if DeepFace fails entirely on an empty frame
            return []

    def draw(self, frame: np.ndarray, faces: List[DetectedFace]) -> np.ndarray:
        """Draw bounding boxes on frame (in-place copy)."""
        out = frame.copy()
        for f in faces:
            cv2.rectangle(out, (f.x, f.y), (f.x + f.w, f.y + f.h), (0, 255, 0), 2)
            label = f"Face ({f.confidence:.0%})"
            cv2.putText(out, label, (f.x, f.y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        return out


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    detector = FaceDetector(mode="haar")
    source   = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    cap      = cv2.VideoCapture(source)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        faces = detector.detect(frame)
        out   = detector.draw(frame, faces)
        cv2.imshow(f"Detected {len(faces)} face(s)", out)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
