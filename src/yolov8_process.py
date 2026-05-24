from ultralytics import YOLO
import cv2
import numpy as np
import os
import sys

# Add project root to path for local imports to work
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.logger import DataLogger
from src.config import *

# 1. Load the Pre-trained Model
# This will download yolov8n.pt if not present
model = YOLO('yolov8n.pt')

# 2. Define which animals to detect (User specified classes)
# 16: dog, 17: cat, 18: horse, 19: sheep, 20: cow,
# 21: elephant, 22: bear, 23: zebra, 24: giraffe
TARGET_ANIMALS = [16, 17, 18, 19, 20, 21, 22, 23, 24]


def main(source="video.mp4"):
    # Initialize Logger (from Phase 5)
    logger = DataLogger()

    # Open Video Source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(
            f"Error: Could not open source {source}. Falling back to webcam...")
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Could not open webcam.")
            return

    print(f"YOLOv8 System Started. Source: {source}")
    print("Press 'q' to quit.")

    # Tracking confirmed detections for the session
    alerted_ids = set()

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        # 4. Run Detection (User provided logic)
        results = model(frame, classes=TARGET_ANIMALS, verbose=False)

        animal_detected = False

        # 5. Process Results
        for result in results:
            boxes = result.boxes
            for i, box in enumerate(boxes):
                # Get coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Get Class ID and Name
                cls_id = int(box.cls[0])
                cls_name = result.names[cls_id]
                conf = float(box.conf[0])

                # Draw a bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{cls_name} {conf:.2f}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                animal_detected = True

                # LOGGING ENHANCEMENT: Capture every frame with a detection
                # In a real system, we'd use the tracker ID, but here we'll log every N frames
                # or unique detections if possible.
                # For this simplified script, we'll log detection events to the CSV.
                if SAVE_SAMPLES:
                    logger.log_detection(cls_name, conf, i, frame)

        # 6. Trigger Alert if needed (User provided logic)
        if animal_detected:
            print("\n🚨 ANIMAL DETECTED! WARNING! 🚨")
            cv2.putText(frame, "WARNING: ANIMAL ON ROAD!", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

        # 7. Display the Feed
        cv2.imshow("Animal Detection System (YOLOv8)", frame)

        # Press 'q' to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("System Shutdown.")


if __name__ == "__main__":
    source_arg = sys.argv[1] if len(sys.argv) > 1 else "video.mp4"
    if source_arg.isdigit():
        source_arg = int(source_arg)
    main(source_arg)
