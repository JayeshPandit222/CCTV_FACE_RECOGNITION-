"""
cameras/__init__.py
===================
Camera management package.

Exposes the thread-safe CameraStream, the multi-camera CameraManager,
and the shared singleton `camera_manager` used across the application.
"""

from cameras.camera_manager import CameraStream, CameraManager, camera_manager

__all__ = [
    "CameraStream",
    "CameraManager",
    "camera_manager",
]
