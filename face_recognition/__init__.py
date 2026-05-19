"""
face_recognition/__init__.py
=============================
Face recognition package.

Exposes:
  - FaceDetector   : multi-mode face detection (Haar / DNN)
  - DetectedFace   : dataclass returned by FaceDetector.detect()
  - FaceRecognizer : DeepFace-based recognition with embedding cache
  - RecognitionResult : dataclass returned by FaceRecognizer.recognize()
"""

from face_recognition.face_detector import FaceDetector, DetectedFace
from face_recognition.face_recognizer import FaceRecognizer, RecognitionResult

__all__ = [
    "FaceDetector",
    "DetectedFace",
    "FaceRecognizer",
    "RecognitionResult",
]
