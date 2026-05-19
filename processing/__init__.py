"""
processing/__init__.py
======================
Attendance processing package.

Exposes AttendanceProcessor, the background pipeline that:
  1. Grabs frames from active cameras
  2. Detects faces via FaceDetector
  3. Recognises faces via FaceRecognizer
  4. Logs movements and updates attendance records in the database
"""

from processing.processor import AttendanceProcessor

__all__ = [
    "AttendanceProcessor",
]
