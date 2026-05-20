"""
routes/student_routes.py  –  Student CRUD + face registration
"""

import os, json, base64
import cv2
import numpy as np
from flask import (Blueprint, render_template, request, redirect,
                   url_for, flash, jsonify, current_app)
from flask_login import login_required
from werkzeug.utils import secure_filename

from database.db import db
from database.models import Student, FaceEmbedding

student_bp = Blueprint("students", __name__)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}


def _allowed(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ── List ──────────────────────────────────────────────────────────────────────

@student_bp.route("/")
@login_required
def list_students():
    q       = request.args.get("q", "").strip()
    branch  = request.args.get("branch", "")
    sem     = request.args.get("semester", "")

    query = Student.query.filter_by(is_active=True)
    if q:
        like = f"%{q}%"
        query = query.filter(
            db.or_(Student.full_name.like(like), Student.rtu_roll_no.like(like))
        )
    if branch:
        query = query.filter_by(branch=branch)
    if sem:
        query = query.filter_by(semester=int(sem))

    students  = query.order_by(Student.rtu_roll_no).all()
    branches  = [r[0] for r in db.session.query(Student.branch).distinct().all()]

    return render_template(
        "students/list.html",
        students=students,
        branches=branches,
        q=q, branch=branch, sem=sem,
    )


# ── Register ──────────────────────────────────────────────────────────────────

@student_bp.route("/register", methods=["GET", "POST"])
@login_required
def register():
    if request.method == "POST":
        rtu_roll_no = request.form.get("rtu_roll_no", "").strip().upper()
        full_name   = request.form.get("full_name",   "").strip()
        email       = request.form.get("email",       "").strip().lower()
        phone       = request.form.get("phone",       "").strip()
        branch      = request.form.get("branch",      "").strip()
        semester    = int(request.form.get("semester", 1))
        section     = request.form.get("section", "A").strip().upper()

        # Validation
        if Student.query.filter_by(rtu_roll_no=rtu_roll_no).first():
            flash("RTU Roll Number already registered.", "danger")
            return redirect(url_for("students.register"))
        if Student.query.filter_by(email=email).first():
            flash("Email already in use.", "danger")
            return redirect(url_for("students.register"))

        # Handle profile image upload
        profile_image_path = None
        file = request.files.get("profile_image")
        if file and file.filename and _allowed(file.filename):
            fn      = secure_filename(f"{rtu_roll_no}_profile.jpg")
            folder  = current_app.config["UPLOAD_FOLDER"]
            os.makedirs(folder, exist_ok=True)
            fpath   = os.path.join(folder, fn)
            file.save(fpath)
            profile_image_path = os.path.join("images", "students", fn)

        # Create student
        student = Student(
            rtu_roll_no   = rtu_roll_no,
            full_name     = full_name,
            email         = email,
            phone         = phone,
            branch        = branch,
            semester      = semester,
            section       = section,
            profile_image = profile_image_path,
        )
        db.session.add(student)
        db.session.commit()

        # Generate face embedding from uploaded image
        if profile_image_path:
            abs_img_path = os.path.join(current_app.root_path, "static", profile_image_path)
            _generate_embedding(student, abs_img_path)

        # Rebuild face recognizer active cache instantly so they are recognized by camera immediately
        try:
            from app import face_recognizer
            face_recognizer.load_embeddings_from_db(current_app._get_current_object())
            print(f"[Register] Successfully reloaded face_recognizer cache after registering {rtu_roll_no}.")
        except Exception as e:
            print(f"[Register] Cache refresh failed: {e}")

        flash(f"Student {full_name} ({rtu_roll_no}) registered successfully!", "success")
        return redirect(url_for("students.detail", student_id=student.id))

    return render_template("students/register.html")


@student_bp.route("/<int:student_id>/edit", methods=["GET", "POST"])
@login_required
def edit(student_id):
    student = Student.query.get_or_404(student_id)
    if request.method == "POST":
        old_roll = student.rtu_roll_no
        new_roll = request.form.get("rtu_roll_no", "").strip().upper()

        # Validation if roll number changes
        if new_roll != old_roll:
            if Student.query.filter_by(rtu_roll_no=new_roll).first():
                flash("RTU Roll Number already registered by another student.", "danger")
                return redirect(url_for("students.edit", student_id=student.id))

        email = request.form.get("email", "").strip().lower()
        if email != student.email:
            if Student.query.filter_by(email=email).first():
                flash("Email already in use by another student.", "danger")
                return redirect(url_for("students.edit", student_id=student.id))

        student.rtu_roll_no = new_roll
        student.full_name   = request.form.get("full_name", "").strip()
        student.email       = email
        student.phone       = request.form.get("phone", "").strip() or None
        student.branch      = request.form.get("branch", "").strip()
        student.semester    = int(request.form.get("semester", 1))
        student.section     = request.form.get("section", "A").strip().upper()

        # Handle profile image upload if provided
        file = request.files.get("profile_image")
        if file and file.filename and _allowed(file.filename):
            fn     = secure_filename(f"{new_roll}_profile.jpg")
            folder = current_app.config["UPLOAD_FOLDER"]
            os.makedirs(folder, exist_ok=True)
            fpath  = os.path.join(folder, fn)
            file.save(fpath)
            student.profile_image = os.path.join("images", "students", fn)

        db.session.commit()

        # Rebuild face recognizer active cache instantly in case details changed
        try:
            from app import face_recognizer
            from flask import current_app
            face_recognizer.load_embeddings_from_db(current_app._get_current_object())
        except Exception:
            pass

        flash(f"Student {student.full_name} updated successfully!", "success")
        return redirect(url_for("students.detail", student_id=student.id))

    return render_template("students/edit.html", student=student)


# ── Detail ────────────────────────────────────────────────────────────────────

@student_bp.route("/<int:student_id>")
@login_required
def detail(student_id):
    student = Student.query.get_or_404(student_id)
    embeddings_count = FaceEmbedding.query.filter_by(student_id=student_id).count()
    return render_template(
        "students/detail.html",
        student=student,
        embeddings_count=embeddings_count,
    )


# ── Add face from webcam capture ──────────────────────────────────────────────

@student_bp.route("/<int:student_id>/add-face", methods=["POST"])
@login_required
def add_face(student_id):
    """
    Accepts a base64-encoded JPEG (from webcam capture in browser).
    Extracts the face embedding and stores it.
    """
    student = Student.query.get_or_404(student_id)
    data = request.get_json()
    if not data or "image" not in data:
        return jsonify({"success": False, "error": "No image data received"}), 400

    # Decode base64 image
    try:
        img_bytes = base64.b64decode(data["image"].split(",")[-1])
        nparr     = np.frombuffer(img_bytes, np.uint8)
        img       = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    except Exception as e:
        return jsonify({"success": False, "error": f"Image decode failed: {e}"}), 400

    if img is None or img.mean() < 5.0:
        return jsonify({"success": False,
                        "error": "Image is blank or unreadable. Make sure the camera is on and your face is visible."}), 400

    # Save image temporarily
    fn     = secure_filename(f"{student.rtu_roll_no}_webcam_{FaceEmbedding.query.filter_by(student_id=student_id).count() + 1}.jpg")
    folder = os.path.join(current_app.root_path, current_app.config["UPLOAD_FOLDER"])
    os.makedirs(folder, exist_ok=True)
    fpath  = os.path.join(folder, fn)
    
    success = cv2.imwrite(fpath, img)
    if not success:
        return jsonify({"success": False, "error": "Failed to save image to disk."}), 500

    # Generate embedding using the absolute path
    ok = _generate_embedding(student, fpath, is_primary=False)
    if not ok:
        return jsonify({"success": False,
                        "error": "No face detected. Please ensure good lighting, face the camera directly, and try again."}), 400

    # Rebuild face recognizer active cache instantly so they are recognized by camera immediately
    try:
        from app import face_recognizer
        from flask import current_app
        face_recognizer.load_embeddings_from_db(current_app._get_current_object())
        print(f"[Webcam Add] Successfully reloaded face_recognizer cache after adding face for {student.rtu_roll_no}.")
    except Exception as e:
        print(f"[Webcam Add] Cache refresh failed: {e}")

    count = FaceEmbedding.query.filter_by(student_id=student_id).count()
    return jsonify({"success": True,
                    "message": f"Face sample saved! Total samples: {count}"})



# ── Delete ────────────────────────────────────────────────────────────────────

@student_bp.route("/<int:student_id>/delete", methods=["POST"])
@login_required
def delete(student_id):
    student = Student.query.get_or_404(student_id)
    roll = student.rtu_roll_no
    name = student.full_name

    # Hard delete student
    db.session.delete(student)
    db.session.commit()

    # Rebuild face recognizer active cache instantly to drop student from camera tracking
    try:
        from app import face_recognizer
        from flask import current_app
        face_recognizer.load_embeddings_from_db(current_app._get_current_object())
    except Exception as e:
        print(f"[Delete] Cache refresh failed: {e}")

    flash(f"Student {name} ({roll}) has been permanently removed.", "success")
    return redirect(url_for("students.list_students"))


# ── Helper ────────────────────────────────────────────────────────────────────

def _generate_embedding(student: Student, image_path: str, is_primary: bool = True) -> bool:
    """Try to generate and store a face embedding for the student."""
    try:
        from deepface import DeepFace
        import cv2

        img = cv2.imread(image_path)
        if img is None:
            print(f"[Embedding] Could not read image: {image_path}")
            return False

        # Reject blank / near-black frames (webcam not ready)
        if img.mean() < 5.0:
            print(f"[Embedding] Image is blank/black, skipping.")
            return False

        # Use DeepFace with enforce_detection=False
        # If the detector fails to find a face bounding box, it will fallback 
        # to extracting the embedding from the entire image frame.
        try:
            from app import face_recognizer
            active_model = face_recognizer.model_name if face_recognizer else "SFace"
        except Exception:
            active_model = "SFace"

        try:
            result = DeepFace.represent(
                img_path=img, 
                model_name=active_model, 
                detector_backend="retinaface",
                enforce_detection=False
            )
        except Exception as e:
            print(f"[Embedding] DeepFace crash: {e}")
            return False

        if not result:
            return False

        embedding = result[0]["embedding"]

        fe = FaceEmbedding(
            student_id = student.id,
            embedding  = json.dumps(embedding),
            image_path = image_path,
            model_name = active_model,
            is_primary = is_primary,
        )
        db.session.add(fe)
        db.session.commit()

        # Update the active AI memory cache instantly without requiring a server reboot
        try:
            from app import face_recognizer
            face_recognizer.add_to_cache(
                student_id=student.id,
                rtu_roll_no=student.rtu_roll_no,
                full_name=student.full_name,
                embedding=embedding
            )
            print(f"[Embedding] Successfully added {student.rtu_roll_no} to active memory cache.")
        except Exception as cache_e:
            print(f"[Embedding] Warning: Failed to add to live cache: {cache_e}")

        return True

    except Exception as e:
        print(f"[Embedding] Error for {student.rtu_roll_no}: {e}")
        return False

