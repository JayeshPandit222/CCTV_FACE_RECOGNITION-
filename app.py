"""
smart_attendance/app.py
=======================
Main Flask application entry point.
Run with: python app.py
"""

import os
from dotenv import load_dotenv

from flask import Flask
from flask_login import LoginManager
from flask_cors import CORS

from database.db import db
from database.models import Admin

from cameras.camera_manager import camera_manager
from face_recognition.face_detector import FaceDetector
from face_recognition.face_recognizer import FaceRecognizer
from processing.processor import AttendanceProcessor

face_detector = FaceDetector(mode="mtcnn")
face_recognizer = FaceRecognizer()
processor = None

from routes.auth_routes import auth_bp
from routes.dashboard_routes import dashboard_bp
from routes.student_routes import student_bp
from routes.camera_routes import camera_bp
from routes.attendance_routes import attendance_bp
from routes.tracking_routes import tracking_bp
from routes.timetable_routes import timetable_bp

load_dotenv()

# ── App Factory ──────────────────────────────────────────────────────────────

def create_app():
    app = Flask(__name__)
    CORS(app)

    # ── Config ────────────────────────────────────────────────────────────────
    app.config["SECRET_KEY"] = os.getenv("SECRET_KEY", "dev-secret-key-change-me")
    app.config["SQLALCHEMY_DATABASE_URI"] = os.getenv("DATABASE_URL", "sqlite:///smart_attendance.db")
    app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
    app.config["UPLOAD_FOLDER"] = os.path.join("static", "images", "students")
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB

    # ── Init extensions ───────────────────────────────────────────────────────
    db.init_app(app)
    
    # Expose singletons to Flask routes
    app.face_recognizer = face_recognizer
    app.camera_manager = camera_manager

    login_manager = LoginManager()
    login_manager.init_app(app)
    login_manager.login_view = "auth.login"
    login_manager.login_message = "Please log in to access the admin panel."
    login_manager.login_message_category = "warning"

    @login_manager.user_loader
    def load_user(user_id):
        return Admin.query.get(int(user_id))

    # ── Blueprints ─────────────────────────────────────────────────────────────
    app.register_blueprint(auth_bp,       url_prefix="/auth")
    app.register_blueprint(dashboard_bp,  url_prefix="/")
    app.register_blueprint(student_bp,    url_prefix="/students")
    app.register_blueprint(camera_bp,     url_prefix="/cameras")
    app.register_blueprint(attendance_bp, url_prefix="/attendance")
    app.register_blueprint(tracking_bp,   url_prefix="/tracking")
    app.register_blueprint(timetable_bp,  url_prefix="/timetable")

    # ── Create DB tables & seed default admin ─────────────────────────────────
    with app.app_context():
        db.create_all()
        _seed_defaults()
        
        # Load face embeddings into memory
        face_recognizer.load_embeddings_from_db(app)

    # ── Start background processor & cameras ──────────────────────────────────
    global processor
    if processor is None:
        processor = AttendanceProcessor(
            app=app,
            camera_manager=camera_manager,
            face_detector=face_detector,
            face_recognizer=face_recognizer,
            confidence_thresh=0.50
        )
        camera_manager.processor = processor
        
        # Start all active IP cameras, but skip local webcams (0) to save battery/privacy
        with app.app_context():
            from database.models import CameraLocation
            cameras = CameraLocation.query.filter_by(is_active=True).all()
            for cam in cameras:
                # Skip local webcams to save resources, unless user explicitly configures them
                if cam.stream_url and cam.stream_url.strip() not in ["0", "1"]:
                    # Request 720p resolution to capture distant faces clearly
                    camera_manager.start_camera(cam.camera_id, cam.stream_url, width=1280, height=720)

        # Prevent starting twice if running with Werkzeug reloader
        if os.environ.get("WERKZEUG_RUN_MAIN") == "true" or not app.debug:
            processor.start()

    return app


def _seed_defaults():
    """Create default admin and camera records if they don't exist."""
    from database.models import Admin, CameraLocation
    from werkzeug.security import generate_password_hash

    if not Admin.query.filter_by(username="admin").first():
        admin = Admin(
            username="admin",
            email="admin@rtu.ac.in",
            password_hash=generate_password_hash("Admin@123"),
            full_name="System Administrator",
            role="superadmin",
        )
        db.session.add(admin)

    default_cameras = [
        {"camera_id": "CAM_001", "name": "Main Gate",       "location": "Main Entrance",    "floor": "Ground", "building": "Admin Block"},
        {"camera_id": "CAM_002", "name": "Library Entry",   "location": "Library Building",  "floor": "Ground", "building": "Library"},
        {"camera_id": "CAM_003", "name": "CS Lab",          "location": "Computer Lab 1",    "floor": "1st",    "building": "Tech Block"},
    ]
    for cam in default_cameras:
        if not CameraLocation.query.filter_by(camera_id=cam["camera_id"]).first():
            db.session.add(CameraLocation(**cam))

    db.session.commit()


# ── Run ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = create_app()
    try:
        app.run(host="0.0.0.0", port=5000, debug=True, threaded=True, ssl_context='adhoc')
    except ImportError:
        print("\n[WARNING] 'pyOpenSSL' is not installed. Falling back to HTTP.")
        print("Camera access will NOT work over IP addresses (e.g. 192.168.x.x) without HTTPS.")
        print("To fix this, run: pip install pyOpenSSL")
        print("Or access the app via http://localhost:5000/\n")
        app.run(host="0.0.0.0", port=5000, debug=True, threaded=True)
