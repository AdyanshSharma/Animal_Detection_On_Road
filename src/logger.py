"""
Data Logger Module for the Animal Detection System.

This module provides the DataLogger class, which handles persistent
storage of detection events. It uses a background thread with a
queue-based architecture to perform all disk I/O operations without
blocking the main video processing loop.

Output:
    - CSV Logs: Daily files in ``data/logs/detections_YYYY-MM-DD.csv``
      with columns: Timestamp, Species, Confidence, Track_ID.
    - Frame Captures: JPEG images in ``data/captures/`` named with
      the format ``YYYYMMDD_HHMMSS_Species_IDn.jpg``.

Classes:
    DataLogger: Thread-safe detection logger with queue-based I/O.

Example:
    >>> from src.logger import DataLogger
    >>> logger = DataLogger()
    >>> logger.log_detection("Dog", 0.92, track_id=5, frame=cv2_frame)
"""
import os
import cv2
import csv
import queue
import threading
from datetime import datetime
from .config import LOG_DIR, CAPTURE_DIR

class DataLogger:
    def __init__(self):
        self.queue = queue.Queue()
        self.stopped = False
        
        # Ensure directories exist
        os.makedirs(LOG_DIR, exist_ok=True)
        os.makedirs(CAPTURE_DIR, exist_ok=True)
        
        # Start background worker thread
        threading.Thread(target=self._worker, daemon=True).start()
        print(f"DataLogger initialized. Logs directed to {LOG_DIR}")

    def _worker(self):
        """Background thread that writes to disk"""
        while not self.stopped:
            try:
                task_type, data = self.queue.get(timeout=1.0)
                
                if task_type == "LOG":
                    self._write_log(data)
                elif task_type == "SAVE":
                    self._write_image(data)
                
                self.queue.task_done()
            except queue.Empty:
                continue

    def _write_log(self, data):
        """Writes entry to daily CSV log"""
        # data: {'species': str, 'conf': float, 'id': int}
        date_str = datetime.now().strftime("%Y-%m-%d")
        log_file = os.path.join(LOG_DIR, f"detections_{date_str}.csv")
        
        file_exists = os.path.isfile(log_file)
        with open(log_file, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["Timestamp", "Species", "Confidence", "Track_ID"])
            
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            writer.writerow([timestamp, data['species'], f"{data['conf']:.4f}", data['id']])

    def _write_image(self, data):
        """Saves frame to disk"""
        # data: {'frame': image, 'filename': str}
        filepath = os.path.join(CAPTURE_DIR, data['filename'])
        cv2.imwrite(filepath, data['frame'])

    def log_detection(self, species, confidence, track_id, frame=None):
        """API: adds log and capture tasks to the queue (non-blocking)"""
        # Save Text Log
        self.queue.put(("LOG", {
            "species": species,
            "conf": confidence,
            "id": track_id
        }))
        
        # Save Image if frame provided
        if frame is not None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{timestamp}_{species}_ID{track_id}.jpg"
            # Crucial: pass a copy of the frame to avoid race conditions
            self.queue.put(("SAVE", {
                "frame": frame.copy(),
                "filename": filename
            }))

    def shutdown(self):
        self.stopped = True
        self.queue.join()
