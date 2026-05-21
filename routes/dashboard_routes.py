"""
routes/dashboard_routes.py  –  Main admin dashboard
"""

from flask import Blueprint, render_template, jsonify
from flask_login import login_required
from datetime import date, datetime, timedelta
from sqlalchemy import func

from database.db import db
from database.models import Student, AttendanceLog, MovementLog, CameraLocation

dashboard_bp = Blueprint("dashboard", __name__)


@dashboard_bp.route("/")
@login_required
def index():
    today = date.today()

    # Summary cards
    total_students  = Student.query.filter_by(is_active=True).count()
    present_today   = db.session.query(func.count(db.distinct(AttendanceLog.student_id))).join(
        Student, AttendanceLog.student_id == Student.id
    ).filter(
        Student.is_active == True,
        AttendanceLog.date == today,
        AttendanceLog.status.in_(["present", "late"])
    ).scalar() or 0
    late_today      = db.session.query(func.count(db.distinct(AttendanceLog.student_id))).join(
        Student, AttendanceLog.student_id == Student.id
    ).filter(
        Student.is_active == True,
        AttendanceLog.date == today,
        AttendanceLog.status == "late"
    ).scalar() or 0
    absent_today    = max(0, total_students - present_today)
    total_movements = MovementLog.query.filter(
        func.date(MovementLog.timestamp) == today
    ).count()

    # Recent movements (last 20)
    recent_movements = (
        db.session.query(MovementLog, Student, CameraLocation)
        .join(Student,        MovementLog.student_id == Student.id)
        .join(CameraLocation, MovementLog.camera_id  == CameraLocation.camera_id)
        .order_by(MovementLog.timestamp.desc())
        .limit(20)
        .all()
    )

    # Weekly attendance trend (last 7 days)
    weekly = []
    for i in range(6, -1, -1):
        d = today - timedelta(days=i)
        cnt = db.session.query(func.count(db.distinct(AttendanceLog.student_id))).join(
            Student, AttendanceLog.student_id == Student.id
        ).filter(
            Student.is_active == True,
            AttendanceLog.date   == d,
            AttendanceLog.status.in_(["present", "late"])
        ).scalar() or 0
        weekly.append({"date": d.strftime("%d %b"), "count": cnt})

    # Active cameras
    active_cams = CameraLocation.query.filter_by(is_active=True).all()

    return render_template(
        "dashboard/index.html",
        total_students  = total_students,
        present_today   = present_today,
        late_today      = late_today,
        absent_today    = absent_today,
        total_movements = total_movements,
        recent_movements = recent_movements,
        weekly          = weekly,
        active_cams     = active_cams,
        today_str       = today.strftime("%A, %d %B %Y"),
    )


@dashboard_bp.route("/api/live-feed")
@login_required
def live_feed_api():
    """Return latest recognition results from the processor (polled by JS)."""
    try:
        from app import processor
        # Convert the internal dict-based cache to lists for the frontend
        res = {k: list(v.values()) if isinstance(v, dict) else v for k, v in processor.latest_results.items()}
        return jsonify(res)
    except Exception:
        return jsonify({})


@dashboard_bp.route("/api/stats")
@login_required
def stats_api():
    today = date.today()
    total    = Student.query.filter_by(is_active=True).count()
    present  = db.session.query(func.count(db.distinct(AttendanceLog.student_id))).join(
        Student, AttendanceLog.student_id == Student.id
    ).filter(
        Student.is_active == True,
        AttendanceLog.date == today,
        AttendanceLog.status.in_(["present", "late"])
    ).scalar() or 0
    return jsonify({
        "total":   total,
        "present": present,
        "absent":  max(0, total - present),
        "time":    datetime.now().strftime("%H:%M:%S"),
    })
