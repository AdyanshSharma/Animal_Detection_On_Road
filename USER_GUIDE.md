# 📖 User Guide — Animal Detection System

Welcome to the **Animal Detection and Classification System** user guide. This document will walk you through everything you need to know to set up, run, and use the system effectively.

---

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [Installation](#2-installation)
3. [Running with Webcam (Live Detection)](#3-running-with-webcam-live-detection)
4. [Running with a Video File](#4-running-with-a-video-file)
5. [Using YOLOv8 Mode](#5-using-yolov8-mode)
6. [Understanding the Output](#6-understanding-the-output)
7. [Reviewing Saved Data](#7-reviewing-saved-data)
8. [Configuration Reference](#8-configuration-reference)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. Prerequisites

Before running the system, ensure you have the following:

| Requirement | Minimum | Recommended |
|-------------|---------|-------------|
| **Python** | 3.10 | 3.11+ |
| **OS** | Windows 10 | Windows 11 |
| **RAM** | 4 GB | 8 GB+ |
| **CPU** | Any modern x86_64 | AMD Ryzen / Intel Core i5+ |
| **GPU** | Not required | NVIDIA GPU (optional, for faster inference) |
| **Webcam** | Any USB/built-in | 720p or higher |

> **Note:** The system is optimized for CPU-only execution. A GPU will speed up inference but is not required.

---

## 2. Installation

### Step 1: Clone or Download the Project

```bash
git clone https://github.com/your-username/AnimalDetection.git
cd AnimalDetection
```

### Step 2: Create a Virtual Environment (Recommended)

```bash
python -m venv venv
venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

This will install:
- `ultralytics` — YOLO model framework
- `opencv-python` — Video capture and image processing
- `lapx` — Linear Assignment Problem solver (for tracking)

### Step 4: Verify Installation

```bash
python -c "from ultralytics import YOLO; print('✅ Installation successful!')"
```

---

## 3. Running with Webcam (Live Detection)

This is the simplest way to test the system. It uses your laptop/desktop webcam as the video source.

```bash
python main.py
```

**What happens:**
1. The system loads the YOLOv11 model (downloads on first run).
2. Your webcam activates and a video window appears.
3. Animals in the camera view will be highlighted with colored bounding boxes.
4. Audio beeps will sound when a new animal is confirmed.
5. Press **`q`** to stop the system.

**Expected Console Output:**
```
Initializing AnimalDetector with yolo11n.pt...
DataLogger initialized. Logs directed to data/logs
--- Animal Detection System Started ---
Source: 0 | Min Confirmation: 3 frames
Press 'q' to quit.
```

---

## 4. Running with a Video File

To analyze a pre-recorded road video:

```bash
python main.py path/to/your/video.mp4
```

**Example:**
```bash
python main.py C:\Users\UTSAV\Videos\road_footage.mp4
```

**What happens:**
- The system replays the video and runs detection on every frame.
- Detected animals are highlighted with bounding boxes.
- The system logs all detections and saves image captures.
- When the video ends, a session summary is printed.

**Supported Formats:** `.mp4`, `.avi`, `.mkv`, `.mov`

---

## 5. Using YOLOv8 Mode

The system includes an alternative pipeline using YOLOv8 with a wider range of detectable animals.

```bash
python src/yolov8_process.py path/to/video.mp4
```

**Key Differences from the main pipeline:**

| Feature | main.py (YOLOv11) | yolov8_process.py (YOLOv8) |
|---------|-------------------|---------------------------|
| Tracking | BoT-SORT (stable IDs) | No tracking |
| Anti-Flicker | 3-frame buffer | None |
| Species | Dog, Horse, Goat, Cow | + Cat, Elephant, Bear, Zebra, Giraffe |
| Audio Alerts | Yes (threaded) | Console-only |
| Data Logging | Yes | Yes |

---

## 6. Understanding the Output

### Video Window

When the system is running, you will see a video window with the following overlays:

- **Bounding Boxes** — Colored rectangles around detected animals:
  - 🔵 Blue = Dog
  - 🟢 Green = Horse
  - 🟡 Yellow = Goat
  - 🔴 Red = Cow

- **Labels** — Each box shows the species name and tracking ID (e.g., "Dog #3").

- **Warning Banner** — A red semi-transparent bar appears at the top when an animal is detected, reading: *"!!! ANIMAL DETECTED - PROCEED WITH CAUTION !!!"*

- **Performance Info** — The top-left corner shows real-time latency (ms) and FPS.

### Console Output

The console shows:
- **Initialization messages** — Model loading and logger setup.
- **Alert messages** — `🚨 [ALERT] Dog #2 detected with 90.14%`
- **Session Summary** — Printed when you press `q`:

```
==============================
      SESSION SUMMARY
==============================
Dog       : 3
Horse     : 0
Goat      : 1
Cow       : 2
==============================
System Shutdown.
```

---

## 7. Reviewing Saved Data

All detection events are automatically saved for later analysis.

### CSV Logs

**Location:** `data/logs/detections_YYYY-MM-DD.csv`

Open in Excel, Google Sheets, or any spreadsheet application:

| Timestamp | Species | Confidence | Track_ID |
|-----------|---------|-----------|----------|
| 2026-04-11 17:30:15 | Dog | 0.9014 | 2 |
| 2026-04-11 17:30:22 | Cow | 0.5309 | 6 |

### Frame Captures

**Location:** `data/captures/`

Each image is named with the detection timestamp and species:
```
20260411_173015_Dog_ID2.jpg
20260411_173022_Cow_ID6.jpg
```

These images include the bounding boxes and labels, making them useful for:
- Manual review and validation
- Building a dataset for future model training
- Including as evidence in reports

---

## 8. Configuration Reference

All tunable parameters are located in `src/config.py`. Here is a complete reference:

### Detection Settings

| Parameter | Default | Description |
|-----------|---------|-------------|
| `TARGET_CLASSES` | `[16, 17, 18, 19]` | COCO class IDs to detect |
| `CLASS_NAMES` | `{16: "Dog", ...}` | Human-readable labels |
| `MIN_CONFIDENCE` | `0.5` | Minimum confidence threshold (0.0 to 1.0) |
| `CONFIRMATION_THRESHOLD` | `3` | Frames before confirming a detection |
| `MODEL_PATH` | `yolo11n.onnx` | Path to YOLO model weights |
| `IMG_SIZE` | `320` | Input image size (lower = faster, less accurate) |

### Alert Settings

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ALERT_SOUND_FREQ` | `1000` Hz | Audio beep frequency |
| `ALERT_SOUND_DURATION` | `500` ms | Audio beep duration |

### UI Settings

| Parameter | Default | Description |
|-----------|---------|-------------|
| `BANNER_HEIGHT` | `60` px | Warning banner height |
| `BANNER_COLOR` | `(0, 0, 255)` | Banner color (BGR format, default: Red) |
| `BANNER_ALPHA` | `0.4` | Banner transparency (0.0 = invisible, 1.0 = opaque) |

### Logging Settings

| Parameter | Default | Description |
|-----------|---------|-------------|
| `LOG_DIR` | `data/logs` | Directory for CSV log files |
| `CAPTURE_DIR` | `data/captures` | Directory for captured images |
| `SAVE_SAMPLES` | `True` | Enable/disable all data logging |

---

## 9. Troubleshooting

### Problem: `FileNotFoundError: 'yolo11n.onnx' does not exist`

**Cause:** The optimized ONNX model hasn't been generated yet.

**Solution:** The system automatically falls back to `yolo11n.pt`. If you want the optimized version, run:
```bash
python scripts/optimize_model.py
```

### Problem: `ModuleNotFoundError: No module named 'src'`

**Cause:** You are running a script from an unexpected directory.

**Solution:** Always run commands from the project root directory:
```bash
cd AnimalDetection
python main.py
```

### Problem: `Error: Could not open source 0`

**Cause:** No webcam is available, or it is being used by another application.

**Solution:**
1. Close other applications using the webcam (Zoom, Teams, etc.).
2. Try using a video file instead: `python main.py video.mp4`

### Problem: No audio alerts are playing

**Cause:** The `winsound` module is Windows-only.

**Solution:** Ensure you are running on Windows. For Linux/macOS, consider replacing `winsound` with `playsound` in `src/alerts.py`.

### Problem: Detection is slow (< 10 FPS)

**Solution:**
1. Reduce `IMG_SIZE` in `src/config.py` from `320` to `256`.
2. Generate the ONNX model: `python scripts/optimize_model.py`
3. Close other CPU-heavy applications.

---

*This guide was created as part of the Animal Detection System project. For technical details, see the source code docstrings or the README.md.*
