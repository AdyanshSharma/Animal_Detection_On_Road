"""
Configuration Module for the Animal Detection System.

This module centralizes all tunable parameters and constants used across
the detection pipeline. Modifying values here will affect the behavior
of the detector, alert system, UI overlays, and data logging.

Sections:
    - Target Classes: COCO dataset class IDs for animals of interest.
    - Label Mapping: Human-readable species names for each class ID.
    - Stability Settings: Tracking confirmation and confidence thresholds.
    - UI Settings: Colors, banner dimensions, and overlay transparency.
    - Logging Constants: Output directories for CSV logs and image captures.

Note:
    Class ID 18 (Sheep in COCO) is remapped to 'Goat' as a proxy,
    since goats are more commonly found on Indian roads than sheep.
"""

# COCO IDs: 16: dog, 17: horse, 18: sheep, 19: cow
TARGET_CLASSES = [16, 17, 18, 19]

# Label Mapping
CLASS_NAMES = {
    16: "Dog",
    17: "Horse",
    18: "Goat", # Sheep proxy
    19: "Cow"
}

# Stability Settings
CONFIRMATION_THRESHOLD = 3  # Minimum consecutive frames before alert
MEMORY_THRESHOLD = 10        # Frames to remember an object after it's lost
MIN_CONFIDENCE = 0.5        # Minimum detection confidence
MODEL_PATH = "yolo11n.onnx"
IMG_SIZE = 320              # Processing resolution for CPU efficiency

# UI Settings
COLORS = {
    16: (255, 0, 0),    # Blue (Dog)
    17: (0, 255, 0),    # Green (Horse)
    18: (0, 255, 255),  # Yellow (Goat)
    19: (0, 0, 255)     # Red (Cow)
}

# Phase 3 UI Constants
ALERT_SOUND_FREQ = 1000      # Hz
ALERT_SOUND_DURATION = 500   # ms
BANNER_HEIGHT = 60
BANNER_COLOR = (0, 0, 255)   # Red
BANNER_ALPHA = 0.4           # Transparency

# Phase 5 Logging Constants
LOG_DIR = "data/logs"
CAPTURE_DIR = "data/captures"
SAVE_SAMPLES = True
