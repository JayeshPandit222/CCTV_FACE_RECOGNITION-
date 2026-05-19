"""
database/__init__.py
====================
Database package — exposes the SQLAlchemy instance and all ORM models.
"""

from database.db import db
from database.models import (
    Admin,
    Student,
    FaceEmbedding,
    CameraLocation,
    AttendanceLog,
    MovementLog,
)

__all__ = [
    "db",
    "Admin",
    "Student",
    "FaceEmbedding",
    "CameraLocation",
    "AttendanceLog",
    "MovementLog",
]
