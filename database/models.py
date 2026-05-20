"""
database/models.py
==================
All ORM models for the Smart Attendance System.

Tables:
  - admins             (admin login accounts)
  - students           (registered students with RTU roll numbers)
  - face_embeddings    (stored face vectors per student)
  - camera_locations   (camera registry with location metadata)
  - attendance_logs    (daily attendance records)
  - movement_logs      (every camera-detection event)
"""

from datetime import datetime, date, time
from flask_login import UserMixin
from database.db import db


# ─────────────────────────────────────────────────────────────────────────────
# Admin
# ─────────────────────────────────────────────────────────────────────────────

class Admin(UserMixin, db.Model):
    __tablename__ = "admins"

    id            = db.Column(db.Integer,     primary_key=True)
    username      = db.Column(db.String(50),  unique=True, nullable=False)
    email         = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)
    full_name     = db.Column(db.String(100), nullable=False)
    role          = db.Column(db.String(20),  default="admin")   # superadmin | admin
    is_active     = db.Column(db.Boolean,     default=True)
    created_at    = db.Column(db.DateTime,    default=datetime.utcnow)
    last_login    = db.Column(db.DateTime,    nullable=True)

    def __repr__(self):
        return f"<Admin {self.username}>"


# ─────────────────────────────────────────────────────────────────────────────
# Student
# ─────────────────────────────────────────────────────────────────────────────

class Student(db.Model):
    __tablename__ = "students"

    id            = db.Column(db.Integer,     primary_key=True)
    rtu_roll_no   = db.Column(db.String(20),  unique=True, nullable=False, index=True)
    full_name     = db.Column(db.String(100), nullable=False)
    email         = db.Column(db.String(120), unique=True, nullable=False)
    phone         = db.Column(db.String(15),  nullable=True)
    branch        = db.Column(db.String(50),  nullable=False)   # CSE, ECE, ME …
    semester      = db.Column(db.Integer,     nullable=False)
    section       = db.Column(db.String(5),   default="A")
    profile_image = db.Column(db.String(255), nullable=True)    # path relative to static/
    is_active     = db.Column(db.Boolean,     default=True)
    registered_at = db.Column(db.DateTime,    default=datetime.utcnow)

    # Relationships
    face_embeddings = db.relationship("FaceEmbedding",  back_populates="student", cascade="all, delete-orphan")
    attendance_logs = db.relationship("AttendanceLog",  back_populates="student", cascade="all, delete-orphan")
    movement_logs   = db.relationship("MovementLog",    back_populates="student", cascade="all, delete-orphan")
    lecture_attendances = db.relationship("LectureAttendance", back_populates="student", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<Student {self.rtu_roll_no} – {self.full_name}>"

    @property
    def attendance_percentage(self):
        total = AttendanceLog.query.filter_by(student_id=self.id).count()
        if total == 0:
            return 0.0
        present = AttendanceLog.query.filter(
            AttendanceLog.student_id == self.id,
            AttendanceLog.status.in_(["present", "late"])
        ).count()
        return round((present / total) * 100, 2)


# ─────────────────────────────────────────────────────────────────────────────
# Face Embedding
# ─────────────────────────────────────────────────────────────────────────────

class FaceEmbedding(db.Model):
    __tablename__ = "face_embeddings"

    id           = db.Column(db.Integer,    primary_key=True)
    student_id   = db.Column(db.Integer,    db.ForeignKey("students.id"), nullable=False, index=True)
    embedding    = db.Column(db.Text,       nullable=False)   # JSON-serialized float list
    image_path   = db.Column(db.String(255), nullable=True)   # source image path
    model_name   = db.Column(db.String(50), default="VGG-Face")
    created_at   = db.Column(db.DateTime,  default=datetime.utcnow)
    is_primary   = db.Column(db.Boolean,   default=False)     # best/primary embedding

    student = db.relationship("Student", back_populates="face_embeddings")

    def __repr__(self):
        return f"<FaceEmbedding student_id={self.student_id}>"


# ─────────────────────────────────────────────────────────────────────────────
# Camera Location
# ─────────────────────────────────────────────────────────────────────────────

class CameraLocation(db.Model):
    __tablename__ = "camera_locations"

    id          = db.Column(db.Integer,    primary_key=True)
    camera_id   = db.Column(db.String(20), unique=True, nullable=False, index=True)
    name        = db.Column(db.String(100), nullable=False)
    location    = db.Column(db.String(200), nullable=False)
    floor       = db.Column(db.String(20),  nullable=True)
    building    = db.Column(db.String(100), nullable=True)
    stream_url  = db.Column(db.String(300), nullable=True)   # rtsp://… or 0,1,2 for webcam
    is_active   = db.Column(db.Boolean,    default=True)
    added_at    = db.Column(db.DateTime,   default=datetime.utcnow)

    movement_logs = db.relationship("MovementLog", back_populates="camera", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<Camera {self.camera_id} @ {self.location}>"


# ─────────────────────────────────────────────────────────────────────────────
# Attendance Log  (one record per student per day)
# ─────────────────────────────────────────────────────────────────────────────

class AttendanceLog(db.Model):
    __tablename__ = "attendance_logs"

    id           = db.Column(db.Integer,    primary_key=True)
    student_id   = db.Column(db.Integer,    db.ForeignKey("students.id"), nullable=False, index=True)
    date         = db.Column(db.Date,       nullable=False, default=date.today, index=True)
    status       = db.Column(db.String(10), default="absent")  # present | absent | late
    first_seen   = db.Column(db.Time,       nullable=True)     # time of first detection
    last_seen    = db.Column(db.Time,       nullable=True)     # time of last detection
    camera_id    = db.Column(db.String(20), nullable=True)     # first seen camera
    total_detections = db.Column(db.Integer, default=0)
    marked_at    = db.Column(db.DateTime,   nullable=True)
    notes        = db.Column(db.String(255), nullable=True)

    student = db.relationship("Student", back_populates="attendance_logs")

    __table_args__ = (
        db.UniqueConstraint("student_id", "date", name="uq_student_date"),
    )

    def __repr__(self):
        return f"<Attendance student_id={self.student_id} date={self.date} status={self.status}>"


# ─────────────────────────────────────────────────────────────────────────────
# Movement Log  (one record per detection event)
# ─────────────────────────────────────────────────────────────────────────────

class MovementLog(db.Model):
    __tablename__ = "movement_logs"

    id           = db.Column(db.Integer,    primary_key=True)
    student_id   = db.Column(db.Integer,    db.ForeignKey("students.id"), nullable=False, index=True)
    camera_id    = db.Column(db.String(20), db.ForeignKey("camera_locations.camera_id"), nullable=False, index=True)
    timestamp    = db.Column(db.DateTime,   default=datetime.utcnow, index=True)
    confidence   = db.Column(db.Float,      nullable=True)    # recognition confidence 0–1
    snapshot_path = db.Column(db.String(255), nullable=True)  # saved frame path

    student = db.relationship("Student",        back_populates="movement_logs")
    camera  = db.relationship("CameraLocation", back_populates="movement_logs")

    def __repr__(self):
        return f"<Movement student_id={self.student_id} cam={self.camera_id} @ {self.timestamp}>"


# ─────────────────────────────────────────────────────────────────────────────
# Timetable  (schedule for lectures/labs)
# ─────────────────────────────────────────────────────────────────────────────

class Timetable(db.Model):
    __tablename__ = "timetable"

    id            = db.Column(db.Integer,    primary_key=True)
    branch        = db.Column(db.String(50), nullable=False)
    semester      = db.Column(db.Integer,    nullable=False)
    section       = db.Column(db.String(5),  default="A")
    subject_name  = db.Column(db.String(100), nullable=False)
    day_of_week   = db.Column(db.Integer,    nullable=False)   # 0 = Monday, 6 = Sunday
    start_time    = db.Column(db.Time,       nullable=False)
    end_time      = db.Column(db.Time,       nullable=False)
    camera_id     = db.Column(db.String(20), db.ForeignKey("camera_locations.camera_id"), nullable=False)

    camera = db.relationship("CameraLocation")
    lecture_attendances = db.relationship("LectureAttendance", back_populates="timetable", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<Timetable {self.subject_name} {self.day_of_week} {self.start_time}-{self.end_time}>"


# ─────────────────────────────────────────────────────────────────────────────
# Lecture Attendance  (per-subject attendance)
# ─────────────────────────────────────────────────────────────────────────────

class LectureAttendance(db.Model):
    __tablename__ = "lecture_attendance"

    id           = db.Column(db.Integer,    primary_key=True)
    student_id   = db.Column(db.Integer,    db.ForeignKey("students.id"), nullable=False, index=True)
    timetable_id = db.Column(db.Integer,    db.ForeignKey("timetable.id"), nullable=False, index=True)
    date         = db.Column(db.Date,       nullable=False, default=date.today)
    status       = db.Column(db.String(10), default="absent")  # present | late
    marked_at    = db.Column(db.DateTime,   default=datetime.utcnow)

    student   = db.relationship("Student", back_populates="lecture_attendances")
    timetable = db.relationship("Timetable", back_populates="lecture_attendances")

    __table_args__ = (
        db.UniqueConstraint("student_id", "timetable_id", "date", name="uq_student_lecture_date"),
    )

    def __repr__(self):
        return f"<LectureAtt student_id={self.student_id} class={self.timetable_id} date={self.date}>"
