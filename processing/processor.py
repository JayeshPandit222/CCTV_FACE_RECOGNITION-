"""
tracking/processor.py
=====================
The main processing pipeline that ties everything together.

For each active camera every N frames:
  1. Grab frame from CameraStream
  2. Detect faces (SCRFD)
  3. Track faces across frames (Centroid Tracker)
  4. Recognise each track only once (ArcFace + Qdrant)
  5. Log movement to DB
  6. Update attendance record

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
from collections import OrderedDict

import cv2
import numpy as np
from scipy.spatial import distance as dist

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

class CentroidTracker:
    def __init__(self, max_disappeared=15):
        self.next_object_id = 0
        self.objects = OrderedDict()
        self.disappeared = OrderedDict()
        self.max_disappeared = max_disappeared

    def register(self, centroid, bbox):
        self.objects[self.next_object_id] = (centroid, bbox)
        self.disappeared[self.next_object_id] = 0
        self.next_object_id += 1

    def deregister(self, object_id):
        del self.objects[object_id]
        del self.disappeared[object_id]

    def update(self, rects):
        if len(rects) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.objects

        input_centroids = np.zeros((len(rects), 2), dtype="int")
        for (i, (startX, startY, endX, endY)) in enumerate(rects):
            cX = int((startX + endX) / 2.0)
            cY = int((startY + endY) / 2.0)
            input_centroids[i] = (cX, cY)

        if len(self.objects) == 0:
            for i in range(0, len(input_centroids)):
                self.register(input_centroids[i], rects[i])
        else:
            object_ids = list(self.objects.keys())
            object_centroids = [c for c, _ in self.objects.values()]

            D = dist.cdist(np.array(object_centroids), input_centroids)
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows = set()
            used_cols = set()

            for (row, col) in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue
                if D[row, col] > 100: # Max tracking distance
                    continue

                object_id = object_ids[row]
                self.objects[object_id] = (input_centroids[col], rects[col])
                self.disappeared[object_id] = 0
                used_rows.add(row)
                used_cols.add(col)

            unused_rows = set(range(0, D.shape[0])).difference(used_rows)
            unused_cols = set(range(0, D.shape[1])).difference(used_cols)

            for row in unused_rows:
                object_id = object_ids[row]
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)

            for col in unused_cols:
                self.register(input_centroids[col], rects[col])

        return self.objects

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

        # Tracking variables
        self.trackers: Dict[str, CentroidTracker] = {}
        self.track_identities: Dict[str, Dict[int, dict]] = {}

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
        """Detect → Track → Recognise (only once per track) → Log."""
        faces = self.face_detector.detect(frame)
        print(f"[Debug] Camera {camera_id}: frame shape={frame.shape if frame is not None else None}, detected {len(faces)} faces.")
        
        
        if camera_id not in self.trackers:
            self.trackers[camera_id] = CentroidTracker(max_disappeared=3)
            self.track_identities[camera_id] = {}

        rects = []
        face_img_dict = {}
        for face in faces:
            rect = (face.x, face.y, face.x + face.w, face.y + face.h)
            rects.append(rect)
            face_img_dict[rect] = face

        objects = self.trackers[camera_id].update(rects)

        if not faces:
            self._expire_ui_results(camera_id)
            return

        # Clean up stale track identities
        active_track_ids = set(objects.keys())
        for tid in list(self.track_identities[camera_id].keys()):
            if tid not in active_track_ids:
                del self.track_identities[camera_id][tid]

        for track_id, (centroid, bbox) in objects.items():
            matched_face = None
            for rect, fimg in face_img_dict.items():
                if np.array_equal(rect, bbox):
                    matched_face = fimg
                    break
                    
            # Fetch or initialize identity for this track
            ident = self.track_identities[camera_id].get(track_id)
            
            # If new track OR previously unrecognized, try to recognize again!
            if ident is None or ident.get("student_id") is None:
                if ident is None:
                    ident = {
                        "student_id": None,
                        "rtu_roll_no": "Unknown",
                        "full_name": "Unknown",
                        "confidence": 0.0
                    }
                
                # Try to recognize
                if matched_face is not None:
                    try:
                        result = self.face_recognizer.recognize(frame, matched_face)
                        is_valid = result.recognized and result.confidence >= self.confidence_thresh
                        
                        if is_valid:
                            ident["student_id"] = result.student_id
                            ident["rtu_roll_no"] = result.rtu_roll_no
                            ident["full_name"] = result.full_name
                            ident["confidence"] = result.confidence
                    except Exception as e:
                        pass
                
                self.track_identities[camera_id][track_id] = ident
            with self._lock:
                if camera_id not in self.latest_results or not isinstance(self.latest_results[camera_id], dict):
                    self.latest_results[camera_id] = {}
                    
                # For known students, use student_id. For unknown, use a stable negative track_id.
                ui_id = ident["student_id"] if ident["student_id"] else -(track_id + 1)
                
                # Extract x, y, w, h from tracker bbox [startX, startY, endX, endY]
                self.latest_results[camera_id][ui_id] = {
                    "student_id":  ident["student_id"],
                    "rtu_roll_no": ident["rtu_roll_no"],
                    "full_name":   ident["full_name"],
                    "confidence":  ident["confidence"],
                    "camera_id":   camera_id,
                    "timestamp":   datetime.now().isoformat(),
                    "_ts":         time.time(),
                    "box":         [int(bbox[0]), int(bbox[1]), int(bbox[2]-bbox[0]), int(bbox[3]-bbox[1])]
                }

            if ident["student_id"] is None:
                continue
                
            # Duplicate suppression for Database writes
            if self._is_duplicate(camera_id, ident["student_id"]):
                continue

            self._mark_seen(camera_id, ident["student_id"])

            # Save snapshot
            snapshot_path = None
            if self.save_snapshots:
                snapshot_path = self._save_snapshot(frame, matched_face, ident, camera_id)

            # Persist to DB
            with self.app.app_context():
                self._log_movement(ident["student_id"], camera_id, ident["confidence"], snapshot_path)
                self._update_attendance(ident["student_id"], camera_id)

            logger.info(
                f"[Processor] Track {track_id} Recognised & Logged: {ident['rtu_roll_no']} "
                f"on {camera_id} conf={ident['confidence']:.2%}"
            )

        self._expire_ui_results(camera_id)

    def _expire_ui_results(self, camera_id: str):
        # Expire old UI results (older than 5.0 seconds) to compensate for slow SSD detector lag
        with self._lock:
            if camera_id in self.latest_results and isinstance(self.latest_results[camera_id], dict):
                now_t = time.time()
                to_delete = [sid for sid, data in self.latest_results[camera_id].items() if now_t - data["_ts"] > 0.5]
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
