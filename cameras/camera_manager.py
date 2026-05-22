"""
cameras/camera_manager.py
==========================
Thread-safe camera stream manager.

Supports:
  - USB webcams (source = 0, 1, 2 …)
  - IP / RTSP cameras (source = "rtsp://user:pass@ip/stream")
  - MJPEG HTTP streams (source = "http://ip/video")

Each camera runs in its own background thread and exposes the
latest frame via get_frame() — no blocking reads in the main thread.
"""

import cv2
import threading
import time
import logging
import os
from typing import Optional, Dict, Tuple
import numpy as np

logger = logging.getLogger(__name__)


class CameraStream:
    """
    Single camera stream running in a daemon thread.
    Continuously reads frames; consumers call get_frame().
    """

    def __init__(
        self,
        camera_id:  str,
        source,                        # int or str
        width:  int = 640,
        height: int = 480,
        fps:    int = 15,
    ):
        self.camera_id = camera_id
        self.source    = source
        self.width     = width
        self.height    = height
        self.fps       = fps

        self._cap:    Optional[cv2.VideoCapture] = None
        self._frame:  Optional[np.ndarray]       = None
        self._lock    = threading.Lock()
        self._running = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._frame_count  = 0
        self._drop_count   = 0
        self._last_read_ts = 0.0

    # ── Public API ────────────────────────────────────────────────────────────

    def start(self) -> bool:
        """Open the capture and start the background reader thread asynchronously."""
        self._running.set()
        self._thread = threading.Thread(
            target=self._reader_loop,
            name=f"cam-{self.camera_id}",
            daemon=True,
        )
        self._thread.start()
        logger.info(f"[Camera {self.camera_id}] Started thread for (source={self.source})")
        return True

    def stop(self):
        """Signal the reader thread to stop and release the capture."""
        self._running.clear()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        if self._cap:
            self._cap.release()
        logger.info(f"[Camera {self.camera_id}] Stopped.")

    def get_frame(self) -> Optional[np.ndarray]:
        """Return the most recent frame (thread-safe), or None if not ready."""
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    def is_running(self) -> bool:
        return self._running.is_set()

    @property
    def stats(self) -> dict:
        return {
            "camera_id":   self.camera_id,
            "source":      self.source,
            "frames_read": self._frame_count,
            "frames_drop": self._drop_count,
            "running":     self.is_running(),
        }

    # ── Internal ──────────────────────────────────────────────────────────────

    def _reader_loop(self):
        interval = 1.0 / self.fps
        src = int(self.source) if str(self.source).isdigit() else self.source
        
        # Connect asynchronously so we don't freeze the main app thread
        self._cap = cv2.VideoCapture(src)
        if self._cap.isOpened():
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self._cap.set(cv2.CAP_PROP_FPS,          self.fps)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            
        while self._running.is_set():
            t0 = time.time()
            if self._cap and self._cap.isOpened():
                ret, frame = self._cap.read()
            else:
                ret, frame = False, None
                
            if not ret:
                logger.warning(f"[Camera {self.camera_id}] Frame read failed — retrying in 2s")
                self._drop_count += 1
                time.sleep(2.0)
                # Try to reconnect
                if self._cap:
                    self._cap.release()
                self._cap = cv2.VideoCapture(src)
                if self._cap.isOpened():
                    self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.width)
                    self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                    self._cap.set(cv2.CAP_PROP_FPS,          self.fps)
                    self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                continue

            with self._lock:
                self._frame = frame
            self._frame_count += 1

            elapsed = time.time() - t0
            sleep_t = max(0.0, interval - elapsed)
            time.sleep(sleep_t)


# ─────────────────────────────────────────────────────────────────────────────
# Camera Manager (multi-camera registry)
# ─────────────────────────────────────────────────────────────────────────────

class CameraManager:
    """
    Registry of active camera streams.
    Call start_camera() for each camera at app startup.
    """

    def __init__(self):
        self._streams: Dict[str, CameraStream] = {}

    def start_camera(
        self,
        camera_id:  str,
        source,
        width:  int = 640,
        height: int = 480,
        fps:    int = 15,
    ) -> bool:
        if camera_id in self._streams:
            logger.warning(f"Camera {camera_id} already registered.")
            return True

        stream = CameraStream(camera_id, source, width, height, fps)
        ok = stream.start()
        if ok:
            self._streams[camera_id] = stream
        return ok

    def stop_camera(self, camera_id: str):
        if camera_id in self._streams:
            self._streams.pop(camera_id).stop()

    def stop_all(self):
        for cam_id in list(self._streams):
            self.stop_camera(cam_id)

    def get_frame(self, camera_id: str) -> Optional[np.ndarray]:
        stream = self._streams.get(camera_id)
        return stream.get_frame() if stream else None

    def active_cameras(self) -> list:
        return [cid for cid, s in self._streams.items() if s.is_running()]

    def stats(self) -> list:
        return [s.stats for s in self._streams.values()]

    def generate_mjpeg(self, camera_id: str):
        """
        Generator for MJPEG streaming endpoint.
        Yields multipart JPEG bytes suitable for Flask's Response(stream_with_context).
        """
        while True:
            frame = self.get_frame(camera_id)
            if frame is None:
                # Send a blank grey frame if camera not ready
                frame = np.full((480, 640, 3), 128, dtype=np.uint8)
            else:
                # Draw live tracking bounding boxes directly on the stream
                try:
                    if hasattr(self, 'processor') and self.processor and camera_id in self.processor.latest_results:
                        res = self.processor.latest_results[camera_id]
                        if isinstance(res, dict):
                            for sid, data in res.items():
                                box = data.get("box")
                                if box:
                                    x, y, w, h = box
                                    
                                    # Choose color based on recognition status (BGR)
                                    is_unknown = data.get('full_name') == 'Unknown'
                                    color = (0, 0, 255) if is_unknown else (0, 255, 0)
                                    
                                    # Draw square
                                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                                    # Draw name label
                                    label = f"Unknown" if is_unknown else f"{data['full_name']} ({data['confidence']*100:.0f}%)"
                                    cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                except Exception:
                    pass

            ret, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if not ret:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + jpeg.tobytes()
                + b"\r\n"
            )
            time.sleep(1 / 15)   # cap at 15 fps for streaming


# ── Singleton instance shared across the app ──────────────────────────────────
camera_manager = CameraManager()
