from typing import Optional, Dict, Any
# ─────────────────────────────────────────────
#  utils/plate_reader.py
#  Crops the plate region from a vehicle bounding
#  box and runs PaddleOCR on it.
# ─────────────────────────────────────────────

import numpy as np
import cv2
import re

# PaddleOCR is imported lazily so the app still starts if it's not installed
_ocr = None


def _get_ocr():
    global _ocr
    if _ocr is None:
        from paddleocr import PaddleOCR
        _ocr = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
    return _ocr


# ── Plate region heuristic ───────────────────────────────────────────────────
# In a vehicle bounding box the plate is roughly in the bottom-centre third.
PLATE_ROI_Y_FRAC  = 0.55   # start at 55% down the box
PLATE_ROI_X_FRAC  = 0.15   # 15% inset from each side


def extract_plate_region(frame: np.ndarray, box: list, expand_px: int = 6) -> Optional[np.ndarray]:
    """
    Crop a likely-plate region from a vehicle bounding box.
    box: [x1, y1, x2, y2] in pixel coords.
    """
    x1, y1, x2, y2 = map(int, box)
    h, w = y2 - y1, x2 - x1

    # Plate heuristic crop
    px1 = x1 + int(w * PLATE_ROI_X_FRAC)
    px2 = x2 - int(w * PLATE_ROI_X_FRAC)
    py1 = y1 + int(h * PLATE_ROI_Y_FRAC)
    py2 = y2

    # Add a small expansion for better OCR
    px1 = max(0, px1 - expand_px)
    px2 = min(frame.shape[1], px2 + expand_px)
    py1 = max(0, py1 - expand_px)
    py2 = min(frame.shape[0], py2 + expand_px)

    crop = frame[py1:py2, px1:px2]
    if crop.size == 0:
        return None
    return crop


def preprocess_plate(crop: np.ndarray) -> np.ndarray:
    """Upscale + sharpen the crop for better OCR accuracy."""
    h, w = crop.shape[:2]
    # Upscale to at least 100px height
    scale = max(1, 100 // max(h, 1))
    if scale > 1:
        crop = cv2.resize(crop, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
    # Slight sharpening kernel
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    return cv2.filter2D(crop, -1, kernel)


_PLATE_PATTERN = re.compile(r"[A-Z0-9]{2,8}")


def read_plate(frame: np.ndarray, box: list, min_conf: float = 0.6, expand_px: int = 6) -> dict:
    """
    Main entry point. Returns:
        {'text': str, 'confidence': float, 'crop': np.ndarray | None}
    """
    crop = extract_plate_region(frame, box, expand_px)
    if crop is None:
        return {"text": "", "confidence": 0.0, "crop": None}

    proc = preprocess_plate(crop)

    try:
        ocr    = _get_ocr()
        result = ocr.ocr(proc, cls=True)
        if not result or not result[0]:
            return {"text": "", "confidence": 0.0, "crop": crop}

        # Pick the highest-confidence line
        best_text, best_conf = "", 0.0
        for line in result[0]:
            text, conf = line[1][0], line[1][1]
            # Clean: uppercase, only alphanumeric
            cleaned = "".join(_PLATE_PATTERN.findall(text.upper()))
            if conf > best_conf and cleaned:
                best_conf = conf
                best_text = cleaned

        if best_conf < min_conf:
            return {"text": "", "confidence": best_conf, "crop": crop}

        return {"text": best_text, "confidence": round(best_conf, 3), "crop": crop}

    except Exception as e:
        return {"text": "", "confidence": 0.0, "crop": crop}
