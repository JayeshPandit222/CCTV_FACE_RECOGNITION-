"""
routes/timetable_routes.py
==========================
CRUD operations for the class/lab Timetable.
"""

from flask import Blueprint, render_template, request, redirect, url_for, flash
from flask_login import login_required
from datetime import datetime

from database.db import db
from database.models import Timetable, CameraLocation

timetable_bp = Blueprint("timetable", __name__)

@timetable_bp.route("/")
@login_required
def list_schedule():
    schedule = Timetable.query.order_by(Timetable.day_of_week, Timetable.start_time).all()
    cameras = CameraLocation.query.all()
    
    # Map day index to name for UI
    days = {0: "Monday", 1: "Tuesday", 2: "Wednesday", 3: "Thursday", 4: "Friday", 5: "Saturday", 6: "Sunday"}
    
    return render_template("timetable/list.html", schedule=schedule, cameras=cameras, days=days)


@timetable_bp.route("/add", methods=["POST"])
@login_required
def add():
    branch       = request.form.get("branch").strip()
    semester     = int(request.form.get("semester"))
    section      = request.form.get("section", "A").strip()
    subject_name = request.form.get("subject_name").strip()
    day_of_week  = int(request.form.get("day_of_week"))
    
    start_time_str = request.form.get("start_time")
    end_time_str   = request.form.get("end_time")
    camera_id      = request.form.get("camera_id")

    # Convert string times to python time objects
    start_time = datetime.strptime(start_time_str, "%H:%M").time()
    end_time   = datetime.strptime(end_time_str, "%H:%M").time()

    tt = Timetable(
        branch=branch,
        semester=semester,
        section=section,
        subject_name=subject_name,
        day_of_week=day_of_week,
        start_time=start_time,
        end_time=end_time,
        camera_id=camera_id
    )
    db.session.add(tt)
    db.session.commit()
    
    flash(f"Timetable for {subject_name} added successfully.", "success")
    return redirect(url_for("timetable.list_schedule"))


@timetable_bp.route("/<int:tt_id>/edit", methods=["GET", "POST"])
@login_required
def edit(tt_id):
    tt = Timetable.query.get_or_404(tt_id)
    cameras = CameraLocation.query.all()
    if request.method == "POST":
        tt.branch       = request.form.get("branch").strip()
        tt.semester     = int(request.form.get("semester"))
        tt.section      = request.form.get("section", "A").strip()
        tt.subject_name = request.form.get("subject_name").strip()
        tt.day_of_week  = int(request.form.get("day_of_week"))

        start_time_str = request.form.get("start_time")
        end_time_str   = request.form.get("end_time")
        tt.camera_id   = request.form.get("camera_id")

        # Convert string times to python time objects
        tt.start_time = datetime.strptime(start_time_str, "%H:%M" if len(start_time_str) == 5 else "%H:%M:%S").time()
        tt.end_time   = datetime.strptime(end_time_str, "%H:%M" if len(end_time_str) == 5 else "%H:%M:%S").time()

        db.session.commit()
        flash(f"Timetable for {tt.subject_name} updated successfully.", "success")
        return redirect(url_for("timetable.list_schedule"))

    return render_template("timetable/edit.html", tt=tt, cameras=cameras)


@timetable_bp.route("/<int:tt_id>/delete", methods=["POST"])
@login_required
def delete(tt_id):
    tt = Timetable.query.get_or_404(tt_id)
    db.session.delete(tt)
    db.session.commit()
    flash("Schedule deleted.", "info")
    return redirect(url_for("timetable.list_schedule"))
