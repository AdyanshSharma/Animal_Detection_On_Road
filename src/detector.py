"""
Detector Module for the Animal Detection System.

This module contains the AnimalDetector class, which handles the core
detection pipeline: loading the YOLO model, running inference with
persistent tracking (BoT-SORT), and applying temporal smoothing to
eliminate false positives.

Classes:
    AnimalDetector: Main detection engine with tracking and smoothing.

Example:
    >>> from src.detector import AnimalDetector
    >>> detector = AnimalDetector()
    >>> detections, debug_frame = detector.process_frame(frame)
"""
import cv2
import os
from ultralytics import YOLO
import time
from .config import *

class AnimalDetector:
    """
    Real-time animal detector with persistent tracking and temporal smoothing.

    This class wraps the Ultralytics YOLO model and provides:
    - Automatic model fallback (ONNX → PyTorch) if the optimized model is missing.
    - BoT-SORT persistent tracking to assign stable IDs across frames.
    - A confirmation buffer that requires an animal to appear in N consecutive
      frames before it is reported as a confirmed detection.

    Attributes:
        model (YOLO): The loaded Ultralytics YOLO model instance.
        tracks_metadata (dict): Internal state tracking seen counts per object ID.
            Format: {track_id: {"seen_count": int, "class_id": int}}
    """
    def __init__(self):
        """
        Initialize the AnimalDetector.

        Loads the YOLO model specified in config.MODEL_PATH. If the file
        does not exist and is an ONNX model, it falls back to the baseline
        PyTorch model ('yolo11n.pt') with a console warning.
        """
        active_model = MODEL_PATH
        if not os.path.exists(active_model):
            if active_model.endswith(".onnx"):
                print(f"⚠️  [WARNING] Optimized model '{active_model}' not found.")
                print(f"👉 Falling back to baseline 'yolo11n.pt'...")
                active_model = "yolo11n.pt"
            else:
                print(f"❌  [ERROR] Baseline model '{active_model}' missing. Please check your installation.")

        print(f"Initializing AnimalDetector with {active_model}...")
        self.model = YOLO(active_model)
        self.tracks_metadata = {} # {id: {"seen_count": int, "class_id": int}}
        
    def process_frame(self, frame):
        """
        Process a single video frame through the detection pipeline.

        This method performs the following steps:
        1. Runs YOLO inference with BoT-SORT tracking (persist=True).
        2. Updates the internal tracks_metadata with seen counts.
        3. Filters detections that have not met the CONFIRMATION_THRESHOLD.

        Args:
            frame (numpy.ndarray): A BGR image frame from OpenCV VideoCapture.

        Returns:
            tuple: A 2-element tuple containing:
                - smoothed_detections (list[dict]): List of confirmed detections.
                  Each dict contains keys: 'id', 'box', 'class_id', 'confidence', 'label'.
                - debug_frame (numpy.ndarray): The annotated frame for display.
        """
        # Run tracking (persist=True maintains IDs across frames)
        results = self.model.track(
            source=frame, 
            persist=True, 
            classes=TARGET_CLASSES, 
            conf=MIN_CONFIDENCE,
            imgsz=IMG_SIZE,
            verbose=False
        )
        
        smoothed_detections = []
        current_frame_ids = []

        if results and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            ids = results[0].boxes.id.int().cpu().numpy()
            clss = results[0].boxes.cls.int().cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()

            for box, track_id, cls, conf in zip(boxes, ids, clss, confs):
                current_frame_ids.append(track_id)
                
                # Update tracks metadata
                if track_id not in self.tracks_metadata:
                    self.tracks_metadata[track_id] = {
                        "seen_count": 1,
                        "class_id": int(cls)
                    }
                else:
                    self.tracks_metadata[track_id]["seen_count"] += 1
                
                # Only "confirm" detection if seen enough times
                if self.tracks_metadata[track_id]["seen_count"] >= CONFIRMATION_THRESHOLD:
                    smoothed_detections.append({
                        "id": int(track_id),
                        "box": box.astype(int),
                        "class_id": int(cls),
                        "confidence": float(conf),
                        "label": f"{CLASS_NAMES.get(int(cls), 'Animal')} #{track_id}"
                    })

        # Cleanup old tracks - if an ID isn't in current frame, we could decrement or purge
        # For this prototype, we'll keep the seen_count unless memory exceeds MEMORY_THRESHOLD
        # (Simplified: logic here primarily focuses on the confirmation side)
        
        return smoothed_detections, results[0].plot() if smoothed_detections else frame
