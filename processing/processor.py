"""
tracking/processor.py
=====================
The main processing pipeline that ties everything together.

For each active camera every N frames:
  1. Grab frame from CameraStream
  2. Detect faces (FaceDetector)
  3. Recognise each face (FaceRecognizer)
  4. Log movement to DB
  5. Update attendance record

Runs in a background thread; results are published to a shared
results dict that the dashboard can poll.
"""

import threading
import time
import logging
import os
import json
from datetime import datetime, date, timedelta
from typing import Dict, List, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ── Duplicate-detection cooldown (seconds) per student per camera ─────────────
DUPLICATE_WINDOW_SEC = 30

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


class AttendanceProcessor:
    """
    Background processor.  One instance shared across the app.
    """

    def __init__(
        self,
        app,
        camera_manager,
        face_detector,
        face_recognizer,
        frame_skip:        int   = 3,
        snapshot_dir:      str   = os.path.join("static", "images", "snapshots"),
        save_snapshots:    bool  = False,
        confidence_thresh: float = 0.0,
    ):
        self.app               = app
        self.camera_manager    = camera_manager
        self.face_detector     = face_detector
        self.face_recognizer   = face_recognizer
        self.frame_skip        = frame_skip
        self.snapshot_dir      = snapshot_dir
        self.save_snapshots    = save_snapshots
        self.confidence_thresh = confidence_thresh

        os.makedirs(snapshot_dir, exist_ok=True)

        self._running      = threading.Event()
        self._thread: Optional[threading.Thread] = None

        # { camera_id: { student_id: last_seen_datetime } }
        self._last_seen:   Dict[str, Dict[int, datetime]] = {}

        # Public results (latest recognised faces per camera, for dashboard polling)
        self.latest_results: Dict[str, list] = {}   # camera_id → [RecognitionResult …]
        self._lock = threading.Lock()

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._running.set()
        self._thread = threading.Thread(
            target=self._loop,
            name="attendance-processor",
            daemon=True,
        )
        self._thread.start()
        logger.info("[Processor] Started.")

    def stop(self):
        self._running.clear()
        if self._thread:
            self._thread.join(timeout=5.0)
        logger.info("[Processor] Stopped.")

    # ── Main loop ─────────────────────────────────────────────────────────────

    def _loop(self):
        frame_counters: Dict[str, int] = {}

        while self._running.is_set():
            active_cams = self.camera_manager.active_cameras()

            if not active_cams:
                time.sleep(1.0)
                continue

            for cam_id in active_cams:
                frame_counters.setdefault(cam_id, 0)
                frame_counters[cam_id] += 1

                # Frame-skip: only process every N-th frame
                if frame_counters[cam_id] % self.frame_skip != 0:
                    continue

                frame = self.camera_manager.get_frame(cam_id)
                if frame is None:
                    continue

                try:
                    self._process_frame(cam_id, frame)
                except Exception as e:
                    logger.error(f"[Processor] Crash during frame processing for {cam_id}: {e}")

            time.sleep(0.05)   # ~20 Hz poll rate

    def _process_frame(self, camera_id: str, frame: np.ndarray):
        """Detect → Recognise → Log for a single frame."""
        faces = self.face_detector.detect(frame)
        if not faces:
            return

        results = []
        for i, face in enumerate(faces):
            result = self.face_recognizer.recognize(face.face_img)
            
            is_valid = result.recognized and result.confidence >= self.confidence_thresh

            if not is_valid:
                # Still push to UI so they see the bounding box for 'Unknown' faces
                with self._lock:
                    if camera_id not in self.latest_results or not isinstance(self.latest_results[camera_id], dict):
                        self.latest_results[camera_id] = {}
                    fake_id = -int(time.time() * 1000) - i
                    self.latest_results[camera_id][fake_id] = {
                        "student_id":  None,
                        "rtu_roll_no": "Unknown",
                        "full_name":   "Unknown",
                        "confidence":  0.0,
                        "camera_id":   camera_id,
                        "timestamp":   datetime.now().isoformat(),
                        "_ts":         time.time(),
                        "box":         [int(face.x), int(face.y), int(face.w), int(face.h)]
                    }
                continue

            # UI state update (timestamp attached for expiry)
            with self._lock:
                if camera_id not in self.latest_results or not isinstance(self.latest_results[camera_id], dict):
                    self.latest_results[camera_id] = {}
                self.latest_results[camera_id][result.student_id] = {
                    "student_id":  result.student_id,
                    "rtu_roll_no": result.rtu_roll_no,
                    "full_name":   result.full_name,
                    "confidence":  result.confidence,
                    "camera_id":   camera_id,
                    "timestamp":   datetime.now().isoformat(),
                    "_ts":         time.time(), # For internal expiry
                    "box":         [int(face.x), int(face.y), int(face.w), int(face.h)]
                }

            # Duplicate suppression for Database writes
            if self._is_duplicate(camera_id, result.student_id):
                continue

            self._mark_seen(camera_id, result.student_id)

            # Save snapshot
            snapshot_path = None
            if self.save_snapshots:
                snapshot_path = self._save_snapshot(frame, face, result, camera_id)

            # Persist to DB
            with self.app.app_context():
                self._log_movement(result.student_id, camera_id,
                                   result.confidence, snapshot_path)
                self._update_attendance(result.student_id, camera_id)

            logger.info(
                f"[Processor] Recognised and Logged to DB {result.rtu_roll_no} ({result.full_name}) "
                f"on {camera_id} conf={result.confidence:.2%}"
            )

        # Expire old UI results (older than 3 seconds)
        with self._lock:
            if camera_id in self.latest_results and isinstance(self.latest_results[camera_id], dict):
                now_t = time.time()
                to_delete = [sid for sid, data in self.latest_results[camera_id].items() if now_t - data["_ts"] > 3.0]
                for sid in to_delete:
                    del self.latest_results[camera_id][sid]

    # ── Duplicate suppression ─────────────────────────────────────────────────

    def _is_duplicate(self, camera_id: str, student_id: int) -> bool:
        cam_dict = self._last_seen.get(camera_id, {})
        last = cam_dict.get(student_id)
        if last is None:
            return False
        return (datetime.now() - last).total_seconds() < DUPLICATE_WINDOW_SEC

    def _mark_seen(self, camera_id: str, student_id: int):
        self._last_seen.setdefault(camera_id, {})[student_id] = datetime.now()

    # ── Database writes ───────────────────────────────────────────────────────

    def _log_movement(
        self,
        student_id:    int,
        camera_id:     str,
        confidence:    float,
        snapshot_path: Optional[str],
    ):
        from database.db import db
        from database.models import MovementLog

        log = MovementLog(
            student_id    = student_id,
            camera_id     = camera_id,
            timestamp     = datetime.now(),
            confidence    = confidence,
            snapshot_path = snapshot_path,
        )
        db.session.add(log)
        db.session.commit()

    def _update_attendance(self, student_id: int, camera_id: str):
        from database.db import db
        from database.models import AttendanceLog, Timetable, LectureAttendance, Student

        today      = date.today()
        now        = datetime.now().time()
        now_dt     = datetime.now()

        # 1. Update Daily Attendance (General Campus Presence)
        start_h, start_m = map(int, os.getenv("ATTENDANCE_START_TIME", "09:00").split(":"))
        late_mins = int(os.getenv("LATE_THRESHOLD_MINUTES", "15"))
        late_time = datetime.combine(today, datetime.min.time()).replace(
            hour=start_h, minute=start_m + late_mins
        ).time()

        record = AttendanceLog.query.filter_by(
            student_id=student_id, date=today
        ).first()

        if record is None:
            # First detection today
            status = "present" if now <= late_time else "late"
            record = AttendanceLog(
                student_id       = student_id,
                date             = today,
                status           = status,
                first_seen       = now,
                last_seen        = now,
                camera_id        = camera_id,
                total_detections = 1,
                marked_at        = now_dt,
            )
            db.session.add(record)
        else:
            record.last_seen        = now
            record.total_detections += 1

        # 2. Update Lecture/Timetable Attendance
        student = Student.query.get(student_id)
        if student:
            from sqlalchemy import func
            
            # Find active lectures for this camera and student's semester/day/time
            matching_lectures = Timetable.query.filter(
                Timetable.camera_id == camera_id,
                Timetable.semester == student.semester,
                Timetable.day_of_week == today.weekday(),
                Timetable.start_time <= now,
                Timetable.end_time >= now
            ).all()

            active_lecture = None
            for al in matching_lectures:
                if (
                    normalize_branch(al.branch) == normalize_branch(student.branch)
                    and (al.section or "").strip().upper() == (student.section or "").strip().upper()
                ):
                    active_lecture = al
                    break

            if not active_lecture:
                print(
                    f"[Processor] Student {student.rtu_roll_no} ({student.full_name}) detected on {camera_id} at {now.strftime('%H:%M:%S')}, "
                    f"but no active lecture schedule matched. (Checking for: {student.branch} Sem {student.semester}, Day: {today.weekday()} (Tuesday=1), Time: {now.strftime('%H:%M:%S')}, Camera: {camera_id})"
                )

            if active_lecture:
                # Check if already marked for this lecture today
                lec_att = LectureAttendance.query.filter_by(
                    student_id=student.id,
                    timetable_id=active_lecture.id,
                    date=today
                ).first()

                if not lec_att:
                    # Mark them present for the lecture
                    # (Could add 'late' logic here based on start_time + grace_period)
                    lec_att = LectureAttendance(
                        student_id=student.id,
                        timetable_id=active_lecture.id,
                        date=today,
                        status="present",
                        marked_at=now_dt
                    )
                    db.session.add(lec_att)
                    logger.info(f"[Processor] Marked {student.rtu_roll_no} PRESENT for {active_lecture.subject_name}")

        db.session.commit()

    # ── Snapshot ──────────────────────────────────────────────────────────────

    def _save_snapshot(self, frame, face, result, camera_id: str) -> Optional[str]:
        try:
            ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
            fn  = f"{result.rtu_roll_no}_{camera_id}_{ts}.jpg"
            path = os.path.join(self.snapshot_dir, fn)
            cv2.imwrite(path, frame)
            return path
        except Exception as e:
            logger.warning(f"Snapshot save failed: {e}")
            return None
