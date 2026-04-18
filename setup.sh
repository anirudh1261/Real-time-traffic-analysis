#!/bin/bash
# ─────────────────────────────────────────────
#  setup.sh  —  One-time project setup
#  Run from your project root:
#    cd /Users/mrtlpa/Documents/traffic_vehicle_detection
#    bash setup.sh
# ─────────────────────────────────────────────

set -e
echo ""
echo "══════════════════════════════════════════"
echo "  Traffic Vehicle Detection — Setup"
echo "══════════════════════════════════════════"
echo ""

# ── Python version check ─────────────────────
python_cmd="python3"
PY_VER=$($python_cmd --version 2>&1 | awk '{print $2}')
echo "✔  Python: $PY_VER"

# ── Virtual environment ──────────────────────
if [ ! -d "venv" ]; then
    echo "→  Creating virtual environment..."
    $python_cmd -m venv venv
fi
source venv/bin/activate
echo "✔  Virtual environment active"

# ── Upgrade pip ──────────────────────────────
pip install --upgrade pip --quiet

# ── Core packages ────────────────────────────
echo "→  Installing core packages (this may take a few minutes)..."
pip install ultralytics onnxruntime opencv-python numpy scipy --quiet
echo "✔  Core packages installed"

# ── PaddleOCR (optional but recommended) ────
echo ""
read -p "Install PaddleOCR for number plate reading? (y/n): " -n 1 -r
echo ""
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "→  Installing PaddlePaddle + PaddleOCR..."
    pip install paddlepaddle paddleocr --quiet
    echo "✔  PaddleOCR installed"
else
    echo "⚠  Skipping PaddleOCR — set PLATE_DETECTION = False in config/settings.py"
fi

# ── Flask (optional, for future dashboard) ──
pip install flask --quiet

# ── Download YOLO model ──────────────────────
echo ""
echo "→  Pre-downloading YOLOv8n model weights..."
python3 -c "from ultralytics import YOLO; YOLO('yolov8n.pt')" 2>/dev/null && echo "✔  yolov8n.pt ready" || echo "⚠  Model will download on first run"

# ── Create output folder ─────────────────────
mkdir -p output
echo "✔  output/ folder ready"

echo ""
echo "══════════════════════════════════════════"
echo "  Setup complete!"
echo ""
echo "  NEXT STEPS:"
echo "  1. Activate env:   source venv/bin/activate"
echo "  2. Calibrate:      Edit config/settings.py → CALIBRATION_MODE = True"
echo "                     python main.py   (click 4 road points)"
echo "  3. Run:            python main.py"
echo "  4. Quit:           Press Q in the video window"
echo "══════════════════════════════════════════"
echo ""
