# 🐾 Real-Time Animal Detection and Classification System

> A computer vision system for road safety that detects and classifies animals in real-time using deep learning, providing instant visual and audio alerts to prevent road accidents.

---

## 📋 Table of Contents

- [Abstract](#abstract)
- [Features](#features)
- [System Architecture](#system-architecture)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [How It Works](#how-it-works)
- [Configuration](#configuration)
- [Sample Output](#sample-output)
- [Future Scope](#future-scope)
- [Contributors](#contributors)
- [License](#license)

---

## Abstract

Animal-vehicle collisions are a significant cause of road accidents, particularly in rural and semi-urban areas of India where stray animals frequently wander onto roads. This project presents a **real-time animal detection and classification system** that uses state-of-the-art deep learning models (YOLOv8 and YOLOv11) to identify animals such as **dogs, cows, horses, and goats** from video feeds.

The system processes each video frame through a trained object detection model, applies **persistent tracking** to maintain stable identifications, uses a **temporal confirmation buffer** to eliminate false positives, and triggers **audio-visual alerts** when an animal is confirmed on the road. All detection events are automatically **logged to CSV files** and **captured as image snapshots** for offline analysis.

---

## Features

| Feature | Description |
|---------|-------------|
| **Real-Time Detection** | Processes webcam or video feeds frame-by-frame with < 300ms latency |
| **Multi-Model Support** | Supports both YOLOv11 (optimized) and YOLOv8 (legacy) pipelines |
| **Persistent Tracking** | BoT-SORT tracker assigns stable IDs to each animal across frames |
| **Anti-Flicker Logic** | 3-frame confirmation buffer eliminates momentary false positives |
| **Visual Alerts** | Semi-transparent red warning banners overlay the video feed |
| **Audio Alerts** | Non-blocking threaded beep notifications via system speaker |
| **Data Logging** | Timestamped CSV logs record every detection event |
| **Frame Capture** | Automatic screenshot of each confirmed animal for evidence |
| **Session Statistics** | Summary report of all detected species on program exit |
| **Self-Healing Model Loading** | Automatic fallback from ONNX to PyTorch if optimized model is unavailable |

---

## System Architecture

```
┌──────────────────────────────────────────────────────────┐
│                    INPUT LAYER                           │
│         Webcam (Live Feed) / Video File (.mp4)           │
└──────────────────┬───────────────────────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────────────────────┐
│               DETECTION ENGINE                           │
│                                                          │
│  ┌─────────────┐    ┌──────────────┐    ┌────────────┐  │
│  │  YOLOv11n   │ OR │   YOLOv8n    │    │  Class     │  │
│  │  (main.py)  │    │ (yolov8_     │    │  Filter    │  │
│  │             │    │  process.py) │    │  (config)  │  │
│  └──────┬──────┘    └──────┬───────┘    └─────┬──────┘  │
│         └──────────────────┴──────────────────┘          │
└──────────────────┬───────────────────────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────────────────────┐
│             PROCESSING PIPELINE                          │
│                                                          │
│  ┌──────────────┐  ┌───────────────┐  ┌──────────────┐  │
│  │  BoT-SORT    │  │  Temporal     │  │  Confidence  │  │
│  │  Tracker     │→ │  Smoothing    │→ │  Threshold   │  │
│  │  (persist)   │  │  (3-frame)    │  │  (≥ 50%)     │  │
│  └──────────────┘  └───────────────┘  └──────────────┘  │
└──────────────────┬───────────────────────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────────────────────┐
│               OUTPUT LAYER                               │
│                                                          │
│  ┌──────────┐  ┌───────────┐  ┌──────────┐  ┌────────┐ │
│  │ Visual   │  │  Audio    │  │  CSV     │  │ Frame  │ │
│  │ Overlay  │  │  Alert    │  │  Logger  │  │ Capture│ │
│  │ (OpenCV) │  │ (Thread)  │  │ (Thread) │  │(Thread)│ │
│  └──────────┘  └───────────┘  └──────────┘  └────────┘ │
└──────────────────────────────────────────────────────────┘
```

---

## Technology Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Language** | Python 3.11+ | Core programming language |
| **Object Detection** | YOLOv11n / YOLOv8n | Real-time animal detection |
| **Computer Vision** | OpenCV 4.x | Video capture, frame processing, UI rendering |
| **Deep Learning** | Ultralytics 8.3+ | Model loading, inference, and tracking |
| **Model Optimization** | ONNX Runtime | CPU-optimized inference (2-3x speedup) |
| **Audio** | winsound (Windows) | System-level audio alert generation |
| **Concurrency** | threading, queue | Non-blocking I/O for alerts and logging |
| **Data Storage** | CSV, JPEG | Detection logs and captured frames |

---

## Project Structure

```
AnimalDetection/
├── main.py                      # Primary entry point (YOLOv11 + Tracking)
├── requirements.txt             # Python dependencies
├── yolo11n.pt                   # YOLOv11 Nano model weights
├── yolov8n.pt                   # YOLOv8 Nano model weights (auto-downloaded)
│
├── src/                         # Source modules
│   ├── __init__.py              # Package initializer
│   ├── config.py                # Centralized configuration constants
│   ├── detector.py              # AnimalDetector class (tracking + smoothing)
│   ├── alerts.py                # AlertManager class (threaded audio)
│   ├── logger.py                # DataLogger class (threaded CSV + image saving)
│   ├── detect_baseline.py       # Baseline detection script (no tracking)
│   └── yolov8_process.py        # YOLOv8 video processing pipeline
│
├── data/                        # Runtime-generated output
│   ├── logs/                    # CSV detection logs (daily files)
│   │   └── detections_YYYY-MM-DD.csv
│   └── captures/                # Saved detection frames
│       └── YYYYMMDD_HHMMSS_Species_IDn.jpg
│
├── scripts/                     # Utility scripts
│   └── optimize_model.py        # ONNX model export utility
│
├── docs/                        # Documentation
│   └── USER_GUIDE.md            # Step-by-step usage tutorial
│
└── .gsd/                        # Project management (GSD framework)
    ├── ROADMAP.md               # Development phases
    ├── SPEC.md                  # Project specification
    └── ARCHITECTURE.md          # System design notes
```

---

## Installation

### Prerequisites

- **Python**: 3.10 or higher
- **Operating System**: Windows 10/11 (for audio alerts via `winsound`)
- **Hardware**: Any modern laptop with a CPU (GPU optional but recommended)
- **Webcam**: Built-in or USB webcam (for live detection)

### Step-by-Step Setup

1. **Clone the Repository**
   ```bash
   git clone https://github.com/your-username/AnimalDetection.git
   cd AnimalDetection
   ```

2. **Create a Virtual Environment** (Recommended)
   ```bash
   python -m venv venv
   venv\Scripts\activate        # Windows
   # source venv/bin/activate   # Linux/macOS
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download Model Weights** (Automatic)

   The YOLOv11n and YOLOv8n weights are downloaded automatically on first run. No manual download is required.

5. **(Optional) Generate ONNX Optimized Model**
   ```bash
   python scripts/optimize_model.py
   ```

---

## Usage

### Mode 1: YOLOv11 with Tracking (Recommended)

This is the primary pipeline with persistent tracking, anti-flicker logic, audio alerts, and session statistics.

```bash
# Using webcam (default)
python main.py

# Using a video file
python main.py path/to/video.mp4
```

### Mode 2: YOLOv8 Video Processing

A simplified pipeline using YOLOv8 for direct video-file analysis with data logging.

```bash
# Process a video file
python src/yolov8_process.py path/to/video.mp4

# Fallback to webcam if file not found
python src/yolov8_process.py
```

### Mode 3: Baseline Detection (No Tracking)

A minimal detection script for quick testing without tracking or logging.

```bash
python src/detect_baseline.py path/to/video.mp4
```

### Controls

| Key | Action |
|-----|--------|
| `q` | Quit the application |

---

## How It Works

### 1. Frame Acquisition
The system reads video frames from a webcam or video file using OpenCV's `VideoCapture`.

### 2. Object Detection
Each frame is passed through a YOLO model configured to detect only animal classes from the COCO dataset (Dogs, Horses, Sheep/Goats, Cows).

### 3. Persistent Tracking
The **BoT-SORT** tracker (`model.track(persist=True)`) assigns a unique ID to each detected animal. This ID persists across frames, enabling stable identification.

### 4. Temporal Smoothing
A detection is only "confirmed" after appearing in at least **3 consecutive frames** (configurable via `CONFIRMATION_THRESHOLD`). This eliminates false positives caused by lighting glitches or shadows.

### 5. Alert Generation
When a new animal is confirmed:
- A **red semi-transparent banner** is drawn across the top of the frame
- A **double-beep audio alert** is played in a background thread (non-blocking)
- The event is **logged to a CSV file** with a timestamp
- The frame is **saved as a JPEG snapshot**

### 6. Session Summary
When the user exits (pressing `q`), a summary report is printed showing the total count of each detected species during the session.

---

## Configuration

All system parameters are centralized in `src/config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `TARGET_CLASSES` | `[16, 17, 18, 19]` | COCO class IDs to detect |
| `CLASS_NAMES` | Dog, Horse, Goat, Cow | Human-readable species labels |
| `CONFIRMATION_THRESHOLD` | `3` | Frames required before confirming a detection |
| `MIN_CONFIDENCE` | `0.5` | Minimum detection confidence (50%) |
| `MODEL_PATH` | `yolo11n.onnx` | Path to the YOLO model file |
| `IMG_SIZE` | `320` | Input resolution (lower = faster) |
| `ALERT_SOUND_FREQ` | `1000` Hz | Audio alert frequency |
| `ALERT_SOUND_DURATION` | `500` ms | Audio alert duration |
| `SAVE_SAMPLES` | `True` | Enable/disable frame capture and CSV logging |

---

## Sample Output

### Console Output
```
Initializing AnimalDetector with yolo11n.pt...
DataLogger initialized. Logs directed to data/logs
--- Animal Detection System Started ---
Source: video.mp4 | Min Confirmation: 3 frames
Press 'q' to quit.
🚨 [ALERT] Dog #2 detected with 90.14%
🚨 [ALERT] Cow #6 detected with 53.09%

==============================
      SESSION SUMMARY
==============================
Dog       : 1
Horse     : 0
Goat      : 0
Cow       : 1
==============================
System Shutdown.
```

### CSV Log (`data/logs/detections_2026-04-11.csv`)
```csv
Timestamp,Species,Confidence,Track_ID
2026-04-11 17:30:15,Dog,0.9014,2
2026-04-11 17:30:22,Cow,0.5309,6
```

---

## Future Scope

1. **Edge Deployment** — Port the system to Raspberry Pi or NVIDIA Jetson Nano for in-vehicle installation.
2. **Night Vision** — Integrate infrared camera support and image enhancement for low-light conditions.
3. **Distance Estimation** — Use bounding box dimensions to estimate animal proximity and adjust alert severity.
4. **Mobile Alerts** — Send real-time detection notifications via Telegram Bot or SMS.
5. **Custom Training** — Fine-tune the model on Indian road animal datasets for improved regional accuracy.
6. **Web Dashboard** — Build a Flask/Streamlit interface for reviewing detection history and analytics.

---

## Contributors

| Name | Role |
|------|------|
| Utsav | Developer & Project Lead |

---

## License

This project is developed as part of an academic submission. All rights reserved.

---

<p align="center">
  <i>Built with ❤️ for safer roads using Computer Vision and Deep Learning</i>
</p>
#   A n i m a l _ D e t e c t i o n _ O n _ R o a d  
 