"""
routes/attendance_routes.py  –  Attendance reports and manual override
"""

from flask import Blueprint, render_template, request, redirect, url_for, flash, jsonify
from flask_login import login_required
from datetime import date, datetime
import pandas as pd
from io import BytesIO
from flask import send_file

from database.db import db
from database.models import Student, AttendanceLog

def normalize_branch(b):
    if not b:
        return ""
    b = b.lower().strip()
    # Remove common punctuation / spacing
    for char in [" ", "-", "_", ".", ",", "and", "&"]:
        b = b.replace(char, "")
    b = b.replace("artificialintelligence", "ai")
    b = b.replace("datascience", "ds")
    b = b.replace("computerscience", "cse")
    b = b.replace("electronicscommunication", "ece")
    b = b.replace("informationtechnology", "it")
    # map common abbreviations
    if b in ("aids", "ai+ds"):
        return "aids"
    return b

attendance_bp = Blueprint("attendance", __name__)


# ── Daily report ──────────────────────────────────────────────────────────────

@attendance_bp.route("/")
@login_required
def daily_report():
    selected_date = request.args.get("date", date.today().isoformat())
    try:
        d = date.fromisoformat(selected_date)
    except ValueError:
        d = date.today()

    branch   = request.args.get("branch", "")
    semester = request.args.get("semester", "")

    students_query = Student.query.filter_by(is_active=True)
    if branch:
        students_query = students_query.filter_by(branch=branch)
    if semester:
        students_query = students_query.filter_by(semester=int(semester))

    students = students_query.order_by(Student.rtu_roll_no).all()

    from database.models import LectureAttendance, Timetable
    
    # Build report rows
    rows = []
    for s in students:
        log = AttendanceLog.query.filter_by(student_id=s.id, date=d).first()
        rows.append({
            "student":     s,
            "status":      log.status      if log else "absent",
            "first_seen":  log.first_seen  if log else None,
            "last_seen":   log.last_seen   if log else None,
            "camera_id":   log.camera_id   if log else None,
            "detections":  log.total_detections if log else 0,
        })

    # Build lecture attendance rows
    lecture_rows = []
    # Find all timetables scheduled for this day of the week
    day_idx = d.weekday()
    timetables_today = Timetable.query.filter_by(day_of_week=day_idx).all()
    
    for tt in timetables_today:
        # Find all students who belong in this class (using smart normalize_branch matching)
        all_students = Student.query.filter(
            Student.semester == tt.semester,
            Student.is_active == True
        ).all()

        target_students = [
            s for s in all_students
            if normalize_branch(s.branch) == normalize_branch(tt.branch)
            and (s.section or "").strip().upper() == (tt.section or "").strip().upper()
        ]

        for s in target_students:
            # Check if AI marked them present
            log = LectureAttendance.query.filter_by(
                student_id=s.id, 
                timetable_id=tt.id, 
                date=d
            ).first()

            # ── SMART AUTO-BACKFILL ──────────────────────────────────────────────
            # Checks if student has raw detections on this camera during class hours today.
            # Back-fills database rows seamlessly.
            if not log or log.status == "absent":
                from database.models import MovementLog
                start_dt = datetime.combine(d, tt.start_time)
                end_dt = datetime.combine(d, tt.end_time)

                first_detection = MovementLog.query.filter(
                    MovementLog.student_id == s.id,
                    MovementLog.camera_id == tt.camera_id,
                    MovementLog.timestamp >= start_dt,
                    MovementLog.timestamp <= end_dt
                ).order_by(MovementLog.timestamp.asc()).first()

                if first_detection:
                    # 10 minutes grace period for prompt arrival
                    status = "present" if (first_detection.timestamp - start_dt).total_seconds() <= 600 else "late"
                    if not log:
                        log = LectureAttendance(
                            student_id=s.id,
                            timetable_id=tt.id,
                            date=d,
                            status=status,
                            marked_at=first_detection.timestamp
                        )
                        db.session.add(log)
                    else:
                        log.status = status
                        log.marked_at = first_detection.timestamp
                    
                    db.session.commit()

            lecture_rows.append({
                "student": s,
                "subject": tt.subject_name,
                "time": f"{tt.start_time.strftime('%H:%M')} - {tt.end_time.strftime('%H:%M')}",
                "status": log.status if log else "absent",
                "camera": tt.camera.name
            })

    # ── COMPILING CAMPUS ROAMING & CLASS BUNKING ALERTS ──────────────────
    bunking_rows = []
    roaming_records = AttendanceLog.query.filter(
        AttendanceLog.date == d,
        AttendanceLog.total_detections > 0
    ).all()
    roaming_student_ids = {r.student_id: r for r in roaming_records}

    for tt in timetables_today:
        all_students_sem = Student.query.filter(
            Student.semester == tt.semester,
            Student.is_active == True
        ).all()
        
        cohort_students = [
            s for s in all_students_sem
            if normalize_branch(s.branch) == normalize_branch(tt.branch)
            and (s.section or "").strip().upper() == (tt.section or "").strip().upper()
        ]
        
        for s in cohort_students:
            if s.id in roaming_student_ids:
                log = LectureAttendance.query.filter_by(
                    student_id=s.id,
                    timetable_id=tt.id,
                    date=d
                ).first()
                
                if not log or log.status == "absent":
                    roaming_log = roaming_student_ids[s.id]
                    from database.models import CameraLocation
                    cam = CameraLocation.query.filter_by(camera_id=roaming_log.camera_id).first()
                    cam_name = cam.name if cam else roaming_log.camera_id or "Campus Area"
                    
                    bunking_rows.append({
                        "student": s,
                        "subject": tt.subject_name,
                        "time": f"{tt.start_time.strftime('%H:%M')} - {tt.end_time.strftime('%H:%M')}",
                        "last_seen_time": roaming_log.last_seen.strftime('%H:%M:%S') if roaming_log.last_seen else "—",
                        "last_seen_camera": cam_name,
                        "detections": roaming_log.total_detections
                    })

    total   = len(rows)
    present = sum(1 for r in rows if r["status"] in ("present", "late"))
    absent  = total - present

    branches  = [r[0] for r in db.session.query(Student.branch).distinct().all()]

    return render_template(
        "attendance/daily.html",
        rows=rows,
        lecture_rows=lecture_rows,
        bunking_rows=bunking_rows,
        selected_date=d,
        total=total, present=present, absent=absent,
        branches=branches,
        branch=branch, semester=semester,
    )


# ── Student-level summary ─────────────────────────────────────────────────────

@attendance_bp.route("/student/<int:student_id>")
@login_required
def student_report(student_id):
    student = Student.query.get_or_404(student_id)
    logs = (AttendanceLog.query
            .filter_by(student_id=student_id)
            .order_by(AttendanceLog.date.desc())
            .all())

    total   = len(logs)
    present = sum(1 for l in logs if l.status in ("present", "late"))
    pct     = round((present / total) * 100, 1) if total else 0

    return render_template(
        "attendance/student_report.html",
        student=student,
        logs=logs,
        total=total, present=present,
        absent=total - present,
        pct=pct,
    )


# ── Manual mark ───────────────────────────────────────────────────────────────

@attendance_bp.route("/mark", methods=["POST"])
@login_required
def manual_mark():
    student_id = int(request.form["student_id"])
    status     = request.form["status"]          # present | absent | late
    d          = date.fromisoformat(request.form.get("date", date.today().isoformat()))
    note       = request.form.get("notes", "Manual override")

    log = AttendanceLog.query.filter_by(student_id=student_id, date=d).first()
    if log:
        log.status = status
        log.notes  = note
    else:
        log = AttendanceLog(student_id=student_id, date=d, status=status,
                            marked_at=datetime.now(), notes=note)
        db.session.add(log)
    db.session.commit()
    flash("Attendance updated.", "success")
    return redirect(request.referrer or url_for("attendance.daily_report"))


# ── CSV export ────────────────────────────────────────────────────────────────

@attendance_bp.route("/export")
@login_required
def export_csv():
    d_str = request.args.get("date", date.today().isoformat())
    try:
        d = date.fromisoformat(d_str)
    except ValueError:
        d = date.today()

    students = Student.query.filter_by(is_active=True).order_by(Student.rtu_roll_no).all()
    rows = []
    for s in students:
        log = AttendanceLog.query.filter_by(student_id=s.id, date=d).first()
        rows.append({
            "RTU Roll No":  s.rtu_roll_no,
            "Name":         s.full_name,
            "Branch":       s.branch,
            "Semester":     s.semester,
            "Status":       log.status      if log else "absent",
            "First Seen":   str(log.first_seen) if log and log.first_seen else "",
            "Last Seen":    str(log.last_seen)  if log and log.last_seen  else "",
            "Detections":   log.total_detections if log else 0,
        })

    df  = pd.DataFrame(rows)
    buf = BytesIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return send_file(
        buf,
        as_attachment=True,
        download_name=f"attendance_{d_str}.csv",
        mimetype="text/csv",
    )
