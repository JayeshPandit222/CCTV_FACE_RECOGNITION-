"""
routes/tracking_routes.py  –  Location tracking and movement timeline
"""

from flask import Blueprint, render_template, request, jsonify
from flask_login import login_required
from datetime import datetime, date, timedelta

from database.db import db
from database.models import Student, MovementLog, CameraLocation

tracking_bp = Blueprint("tracking", __name__)


# ── Search / Timeline ─────────────────────────────────────────────────────────

@tracking_bp.route("/")
@login_required
def search():
    q           = request.args.get("q", "").strip()
    selected_date = request.args.get("date", date.today().isoformat())
    student     = None
    timeline    = []

    try:
        d = date.fromisoformat(selected_date)
    except ValueError:
        d = date.today()

    if q:
        student = (
            Student.query
            .filter(
                db.or_(
                    Student.rtu_roll_no.ilike(f"%{q}%"),
                    Student.full_name.ilike(f"%{q}%"),
                )
            )
            .filter_by(is_active=True)
            .first()
        )

        if student:
            movements = (
                db.session.query(MovementLog, CameraLocation)
                .join(CameraLocation, MovementLog.camera_id == CameraLocation.camera_id)
                .filter(
                    MovementLog.student_id == student.id,
                    db.func.date(MovementLog.timestamp) == d,
                )
                .order_by(MovementLog.timestamp.asc())
                .all()
            )
            timeline = [
                {
                    "time":         m.timestamp.strftime("%H:%M:%S"),
                    "camera_id":    c.camera_id,
                    "camera_name":  c.name,
                    "location":     c.location,
                    "building":     c.building or "",
                    "floor":        c.floor or "",
                    "confidence":   f"{m.confidence:.1%}" if m.confidence else "N/A",
                    "snapshot":     m.snapshot_path or "",
                }
                for m, c in movements
            ]

    recent_detections = (
        db.session.query(MovementLog, Student, CameraLocation)
        .join(Student,        MovementLog.student_id == Student.id)
        .join(CameraLocation, MovementLog.camera_id  == CameraLocation.camera_id)
        .filter(db.func.date(MovementLog.timestamp) == d)
        .order_by(MovementLog.timestamp.desc())
        .limit(50)
        .all()
    )

    return render_template(
        "tracking/search.html",
        q=q,
        selected_date=d,
        student=student,
        timeline=timeline,
        recent=recent_detections,
    )


# ── API: student timeline JSON (for chart) ────────────────────────────────────

@tracking_bp.route("/api/timeline/<int:student_id>")
@login_required
def timeline_api(student_id):
    d_str = request.args.get("date", date.today().isoformat())
    try:
        d = date.fromisoformat(d_str)
    except ValueError:
        d = date.today()

    rows = (
        db.session.query(MovementLog, CameraLocation)
        .join(CameraLocation, MovementLog.camera_id == CameraLocation.camera_id)
        .filter(
            MovementLog.student_id == student_id,
            db.func.date(MovementLog.timestamp) == d,
        )
        .order_by(MovementLog.timestamp.asc())
        .all()
    )

    return jsonify([
        {
            "timestamp":  m.timestamp.isoformat(),
            "camera_id":  c.camera_id,
            "location":   c.location,
            "building":   c.building,
            "confidence": m.confidence,
        }
        for m, c in rows
    ])


# ── API: camera heat-map (detections per camera today) ───────────────────────

@tracking_bp.route("/api/heatmap")
@login_required
def heatmap_api():
    d = date.today()
    rows = (
        db.session.query(
            MovementLog.camera_id,
            CameraLocation.name,
            db.func.count(MovementLog.id).label("count"),
        )
        .join(CameraLocation, MovementLog.camera_id == CameraLocation.camera_id)
        .filter(db.func.date(MovementLog.timestamp) == d)
        .group_by(MovementLog.camera_id, CameraLocation.name)
        .all()
    )
    return jsonify([{"camera_id": r[0], "name": r[1], "count": r[2]} for r in rows])
