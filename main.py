"""
Main Entry Point for the Animal Detection System.

This script orchestrates the complete detection pipeline:
1. Initializes the AnimalDetector (YOLOv11 with tracking).
2. Starts the AlertManager for audio notifications.
3. Starts the DataLogger for CSV logging and frame capture.
4. Processes video frames in a loop with real-time UI overlays.
5. Prints a session summary report on exit.

Usage:
    python main.py                    # Use webcam (default)
    python main.py path/to/video.mp4  # Use a video file

Controls:
    Press 'q' to quit the application.
"""
import cv2
import sys
import time
import numpy as np
from src.detector import AnimalDetector
from src.alerts import AlertManager
from src.logger import DataLogger
from src.config import *

def main(source=0):
    detector = AnimalDetector()
    alerter = AlertManager()
    logger = DataLogger()
    
    # Session Statistics
    session_stats = {name: 0 for name in CLASS_NAMES.values()}
    alerted_ids = set()
    
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: Could not open source {source}")
        return

    print(f"--- Animal Detection System Started ---")
    print(f"Source: {source} | Min Confirmation: {CONFIRMATION_THRESHOLD} frames")
    print("Press 'q' to quit.")

    # Tracking confirmed detections to prevent repeat console logging
    alerted_ids = set()

    while True:
        start_time = time.time()
        ret, frame = cap.read()
        if not ret:
            break

        # Process frame
        detections, debug_frame = detector.process_frame(frame)

        # Draw Warning Banner if any confirmed detections exist
        if detections:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (frame.shape[1], BANNER_HEIGHT), BANNER_COLOR, -1)
            cv2.addWeighted(overlay, BANNER_ALPHA, frame, 1 - BANNER_ALPHA, 0, frame)
            cv2.putText(frame, "!!! ANIMAL DETECTED - PROCEED WITH CAUTION !!!", 
                        (50, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3)

        # Handle Alerts
        for det in detections:
            track_id = det["id"]
            if track_id not in alerted_ids:
                label = CLASS_NAMES.get(det['class_id'], 'Animal')
                print(f"🚨 [ALERT] {det['label']} detected with {det['confidence']:.2%}")
                alerted_ids.add(track_id)
                session_stats[label] += 1
                # Trigger threaded alerts and logging
                alerter.trigger_audio_alert()
                if SAVE_SAMPLES:
                    logger.log_detection(label, det['confidence'], track_id, frame)

            # Manual drawing for custom colors/smoothing override
            x1, y1, x2, y2 = det["box"]
            color = COLORS.get(det["class_id"], (255, 255, 255))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            cv2.putText(frame, det["label"], (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Performance Overlay
        end_time = time.time()
        latency = (end_time - start_time) * 1000
        fps = 1 / (end_time - start_time)
        cv2.putText(frame, f"Latency: {latency:.1f}ms | FPS: {fps:.1f}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Animal Detection - Phase 2 (Stable)", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    
    print("\n" + "="*30)
    print("      SESSION SUMMARY")
    print("="*30)
    for animal, count in session_stats.items():
        print(f"{animal:10}: {count}")
    print("="*30)
    print("System Shutdown.")

if __name__ == "__main__":
    source = sys.argv[1] if len(sys.argv) > 1 else 0
    # Try converting to int for webcam index
    if str(source).isdigit():
        source = int(source)
    main(source)
