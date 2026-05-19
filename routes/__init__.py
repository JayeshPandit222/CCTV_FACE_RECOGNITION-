"""
routes/__init__.py
==================
Flask route blueprints package.

Exposes all blueprint objects so they can be imported and registered
with the Flask application in app.py.

Blueprints:
  - auth_bp        : /auth       — Login / Logout
  - dashboard_bp   : /           — Dashboard & live feed
  - student_bp     : /students   — Student CRUD & face registration
  - camera_bp      : /cameras    — Camera management & MJPEG streaming
  - attendance_bp  : /attendance — Attendance reports & manual override
  - tracking_bp    : /tracking   — Live tracking & recognition results
"""

from routes.auth_routes import auth_bp
from routes.dashboard_routes import dashboard_bp
from routes.student_routes import student_bp
from routes.camera_routes import camera_bp
from routes.attendance_routes import attendance_bp
from routes.tracking_routes import tracking_bp

__all__ = [
    "auth_bp",
    "dashboard_bp",
    "student_bp",
    "camera_bp",
    "attendance_bp",
    "tracking_bp",
]
