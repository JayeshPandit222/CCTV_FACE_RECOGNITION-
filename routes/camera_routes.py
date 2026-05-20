"""
routes/camera_routes.py  –  Camera CRUD + MJPEG stream endpoints
"""

from flask import (Blueprint, render_template, request, redirect,
                   url_for, flash, Response, jsonify, stream_with_context)
from flask_login import login_required

from database.db import db
from database.models import CameraLocation

camera_bp = Blueprint("cameras", __name__)


# ── List / Manage ─────────────────────────────────────────────────────────────

@camera_bp.route("/")
@login_required
def list_cameras():
    cameras = CameraLocation.query.order_by(CameraLocation.camera_id).all()
    try:
        from app import camera_manager
        active = camera_manager.active_cameras()
        stats  = {s["camera_id"]: s for s in camera_manager.stats()}
    except Exception:
        active, stats = [], {}
    return render_template("cameras/list.html", cameras=cameras,
                           active=active, stats=stats)


# ── Add / Edit ────────────────────────────────────────────────────────────────

@camera_bp.route("/add", methods=["GET", "POST"])
@login_required
def add():
    if request.method == "POST":
        cam = CameraLocation(
            camera_id  = request.form["camera_id"].strip().upper(),
            name       = request.form["name"].strip(),
            location   = request.form["location"].strip(),
            floor      = request.form.get("floor", "").strip() or None,
            building   = request.form.get("building", "").strip() or None,
            stream_url = request.form.get("stream_url", "").strip() or None,
        )
        db.session.add(cam)
        db.session.commit()
        flash(f"Camera {cam.camera_id} added.", "success")
        return redirect(url_for("cameras.list_cameras"))
    return render_template("cameras/add.html")


@camera_bp.route("/<camera_id>/edit", methods=["GET", "POST"])
@login_required
def edit(camera_id):
    cam = CameraLocation.query.filter_by(camera_id=camera_id).first_or_404()
    if request.method == "POST":
        cam.name       = request.form["name"].strip()
        cam.location   = request.form["location"].strip()
        cam.floor      = request.form.get("floor", "").strip() or None
        cam.building   = request.form.get("building", "").strip() or None
        cam.stream_url = request.form.get("stream_url", "").strip() or None
        db.session.commit()

        # Stop camera to force restart on next access with new source
        try:
            from app import camera_manager
            camera_manager.stop_camera(camera_id)
        except Exception:
            pass

        flash(f"Camera {camera_id} updated.", "success")
        return redirect(url_for("cameras.list_cameras"))
    return render_template("cameras/edit.html", cam=cam)


@camera_bp.route("/<camera_id>/toggle", methods=["POST"])
@login_required
def toggle(camera_id):
    cam = CameraLocation.query.filter_by(camera_id=camera_id).first_or_404()
    cam.is_active = not cam.is_active
    db.session.commit()
    state = "activated" if cam.is_active else "deactivated"
    flash(f"Camera {camera_id} {state}.", "info")
    return redirect(url_for("cameras.list_cameras"))


@camera_bp.route("/<camera_id>/delete", methods=["POST"])
@login_required
def delete(camera_id):
    cam = CameraLocation.query.filter_by(camera_id=camera_id).first_or_404()
    try:
        from app import camera_manager
        camera_manager.stop_camera(camera_id)
    except Exception:
        pass
    db.session.delete(cam)
    db.session.commit()
    flash(f"Camera {camera_id} has been permanently deleted.", "success")
    return redirect(url_for("cameras.list_cameras"))


# ── Live feed ─────────────────────────────────────────────────────────────────

@camera_bp.route("/live")
@login_required
def live():
    cameras = CameraLocation.query.filter_by(is_active=True).all()
    return render_template("cameras/live.html", cameras=cameras)


@camera_bp.route("/stream/<camera_id>")
def stream(camera_id):
    """MJPEG stream for a specific camera — consumed by <img> tags."""
    try:
        from app import camera_manager
    except ImportError:
        return "Camera system not available", 503

    def gen():
        yield from camera_manager.generate_mjpeg(camera_id)

    return Response(
        stream_with_context(gen()),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@camera_bp.route("/api/start/<camera_id>", methods=["POST"])
@login_required
def start_camera(camera_id):
    cam = CameraLocation.query.filter_by(camera_id=camera_id).first_or_404()
    from app import camera_manager
    src = cam.stream_url if cam.stream_url else "0"
    ok  = camera_manager.start_camera(camera_id, src)
    return jsonify({"success": ok, "camera_id": camera_id})


@camera_bp.route("/api/stop/<camera_id>", methods=["POST"])
@login_required
def stop_camera(camera_id):
    from app import camera_manager
    camera_manager.stop_camera(camera_id)
    return jsonify({"success": True, "camera_id": camera_id})
