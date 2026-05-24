import cv2
from ultralytics import YOLO
import time
import sys

# Class mapping for India road safety prototype
# COCO IDs: 16: dog, 17: horse, 18: sheep, 19: cow
TARGET_CLASSES = [16, 17, 18, 19]
CLASS_NAMES = {
    16: "Dog",
    17: "Horse",
    18: "Goat", # Mapping Sheep to Goat
    19: "Cow"
}

def run_detection(source=0):
    """
    Runs real-time animal detection on the given source.
    Source can be 0 (webcam) or a path to a video file.
    """
    print(f"Loading YOLOv11n model...")
    model = YOLO("yolo11n.pt")
    
    # Open video source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: Could not open video source {source}")
        return

    print(f"Starting detection on source: {source}")
    print("Press 'q' to exit.")

    while True:
        start_time = time.time()
        ret, frame = cap.read()
        if not ret:
            print("Finished processing stream or error reading frame.")
            break

        # Run inference
        # imgsz=320 for faster CPU performance
        results = model.predict(source=frame, classes=TARGET_CLASSES, verbose=False, imgsz=320)

        # Process results
        for r in results:
            boxes = r.boxes
            for box in boxes:
                # Get coordinates
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                # Get class ID
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                label = f"{CLASS_NAMES.get(cls, 'Animal')} {conf:.2f}"

                # Log to console
                print(f"[{time.strftime('%H:%M:%S')}] Detected: {label}")

                # Draw bounding box
                # Blue for Dog, Green for Horse, Yellow for Goat, Red for Cow
                colors = {16: (255, 0, 0), 17: (0, 255, 0), 18: (0, 255, 255), 19: (0, 0, 255)}
                color = colors.get(cls, (255, 255, 255))
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Calculate Latency/FPS
        end_time = time.time()
        latency = (end_time - start_time) * 1000
        fps = 1 / (end_time - start_time)
        cv2.putText(frame, f"Latency: {latency:.1f}ms | FPS: {fps:.1f}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Show frame
        cv2.imshow("Animal Detection Prototype", frame)

        # Exit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Detection stopped.")

if __name__ == "__main__":
    # Check if a video file path was provided
    input_source = 0
    if len(sys.argv) > 1:
        input_source = sys.argv[1]
    
    run_detection(input_source)
