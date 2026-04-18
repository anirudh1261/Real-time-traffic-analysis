#!/usr/bin/env python3
import sys, os, cv2, numpy as np
from datetime import datetime
from collections import defaultdict
import threading
import queue
import time

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from settings import (
    CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT, TARGET_FPS,
    YOLO_MODEL, YOLO_CONF, YOLO_IOU, YOLO_CLASSES,
    CALIBRATION_MODE, ROAD_POINTS_PX, ROAD_WIDTH_M, ROAD_HEIGHT_M,
    SPEED_UNIT, SPEED_MIN_FRAMES,
    SAFE_DISTANCE_M, TAILGATE_ALERT,
    SAVE_VIDEO, OUTPUT_DIR, LOG_CSV, SHOW_WINDOW, WINDOW_SCALE,
)
from speed_estimator import SpeedEstimator
from distance_checker import DistanceChecker
from logger import DetectionLogger

from ultralytics import YOLO
print(f"[Init] Loading {YOLO_MODEL} ...")
model = YOLO(YOLO_MODEL)

CLASS_NAMES = {0:"Person", 1:"Bicycle", 2:"Car", 3:"Moto", 5:"Bus", 7:"Truck"}
COLORS      = {
    0:(255,255,0), 1:(0,200,255), 2:(50,205,50),
    3:(255,140,0), 5:(30,144,255), 7:(220,20,60)
}
DEFAULT_COLOR = (180,180,180)

if CALIBRATION_MODE:
    from calibrator import run as run_calibrator
    run_calibrator(); sys.exit(0)

# ── Threaded camera reader ───────────────────────────────────────────────────
# Reads frames in a background thread so the main loop never waits on cap.read()
class CameraReader:
    def __init__(self, index, w, h, fps):
        self.cap = cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        self.cap.set(cv2.CAP_PROP_FPS,          fps)
        # Small buffer — drop stale frames instead of queuing them
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame  = None
        self.lock   = threading.Lock()
        self.running = True
        self.t = threading.Thread(target=self._reader, daemon=True)
        self.t.start()

    def _reader(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.frame = frame

    def read(self):
        with self.lock:
            return self.frame is not None, (self.frame.copy() if self.frame is not None else None)

    @property
    def width(self):  return int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    @property
    def height(self): return int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    @property
    def fps(self):    return self.cap.get(cv2.CAP_PROP_FPS) or TARGET_FPS

    def release(self):
        self.running = False
        self.t.join(timeout=1)
        self.cap.release()

# ── helpers ──────────────────────────────────────────────────────────────────
def draw_label(frame, text, x1, y1, color):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
    y1 = max(y1, th + 12)
    cv2.rectangle(frame, (x1, y1-th-10), (x1+tw+6, y1), color, -1)
    cv2.putText(frame, text, (x1+3, y1-5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255,255,255), 1, cv2.LINE_AA)

def draw_hud(frame, counts, fps_display):
    total = sum(counts.values())
    lines = [f"FPS: {fps_display:.0f}  |  Total: {total}"] + \
            [f"  {k}: {v}" for k,v in sorted(counts.items())]
    hud_h = 14 + len(lines) * 20
    cv2.rectangle(frame, (0,0), (220, hud_h), (0,0,0), -1)
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (6, 16+i*20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                    (0,255,0) if i==0 else (200,200,200), 1, cv2.LINE_AA)

def main():
    cam = CameraReader(CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT, TARGET_FPS)
    # Wait for first frame
    for _ in range(30):
        ok, _ = cam.read()
        if ok: break
        time.sleep(0.05)

    if not ok:
        print("[Error] Cannot open camera."); sys.exit(1)

    actual_w, actual_h, actual_fps = cam.width, cam.height, cam.fps
    print(f"[Init] Camera: {actual_w}x{actual_h} @ {actual_fps:.0f} FPS")

    writer = None
    if SAVE_VIDEO:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(OUTPUT_DIR, f"detection_{ts}.mp4")
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                 actual_fps, (actual_w, actual_h))
        print(f"[Init] Saving to {out_path}")

    speed_est = SpeedEstimator(
        road_points_px=ROAD_POINTS_PX, road_width_m=ROAD_WIDTH_M,
        road_height_m=ROAD_HEIGHT_M,   unit=SPEED_UNIT,
        min_frames=SPEED_MIN_FRAMES)
    dist_chk = DistanceChecker(
        road_points_px=ROAD_POINTS_PX, road_width_m=ROAD_WIDTH_M,
        road_height_m=ROAD_HEIGHT_M,   safe_distance_m=SAFE_DISTANCE_M)
    logger = DetectionLogger(OUTPUT_DIR) if LOG_CSV else None

    # ── Frame-skip: only run YOLO every N frames ─────────────────────────────
    # Between YOLO frames we reuse the last detections — invisible to the eye
    # at 30fps but halves/thirds the CPU load dramatically.
    YOLO_EVERY_N   = 2          # run YOLO on every 2nd frame (change to 3 if still slow)
    frame_n        = 0
    last_boxes     = []
    last_ids       = []
    last_classes   = []

    # ── Inference resolution ─────────────────────────────────────────────────
    # YOLO runs on a downscaled copy; display stays full resolution
    INFER_W, INFER_H = 640, 384  # must be multiples of 32

    class_counts = defaultdict(int)
    fps_timer    = time.monotonic()
    fps_display  = 0.0
    fps_counter  = 0

    print("[Running] Press Q to quit.\n")

    while True:
        ret, frame = cam.read()
        if not ret or frame is None:
            time.sleep(0.01); continue

        frame_n    += 1
        fps_counter += 1

        # Update FPS display every 30 frames
        if fps_counter >= 30:
            elapsed     = time.monotonic() - fps_timer
            fps_display = fps_counter / elapsed
            fps_counter = 0
            fps_timer   = time.monotonic()

        # ── YOLO inference (frame-skipped) ───────────────────────────────────
        if frame_n % YOLO_EVERY_N == 0:
            small = cv2.resize(frame, (INFER_W, INFER_H))
            results = model.track(
                small, persist=True, conf=YOLO_CONF, iou=YOLO_IOU,
                classes=YOLO_CLASSES, tracker="bytetrack.yaml",
                verbose=False, imgsz=(INFER_H, INFER_W))

            if results[0].boxes is not None and results[0].boxes.id is not None:
                # Scale boxes back to full resolution
                sx = actual_w / INFER_W
                sy = actual_h / INFER_H
                raw = results[0].boxes.xyxy.cpu().numpy()
                scale_mat = np.array([sx, sy, sx, sy])
                last_boxes   = (raw * scale_mat).astype(int)
                last_ids     = results[0].boxes.id.cpu().numpy().astype(int)
                last_classes = results[0].boxes.cls.cpu().numpy().astype(int)
            else:
                last_boxes, last_ids, last_classes = [], [], []

        # ── Draw detections ──────────────────────────────────────────────────
        speed_est.draw_roi(frame)
        vehicle_list, pixel_centers = [], {}
        class_counts.clear()

        for box, tid, cls in zip(last_boxes, last_ids, last_classes):
            cls      = int(cls)
            x1,y1,x2,y2 = box
            cx,cy    = (x1+x2)//2, (y1+y2)//2
            color    = COLORS.get(cls, DEFAULT_COLOR)
            cls_name = CLASS_NAMES.get(cls, "Object")

            class_counts[cls_name] += 1
            pixel_centers[tid] = (cx, cy)
            vehicle_list.append({"track_id": tid, "cx": cx, "cy": cy, "label": cls_name})

            speed     = speed_est.update(tid, cx, cy)
            speed_val = speed if speed is not None else speed_est.get_speed(tid)
            speed_str = f"{speed_val:.0f} {SPEED_UNIT.upper()}" if speed_val else "--"

            cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
            draw_label(frame, f"#{tid} {cls_name} {speed_str}", x1, y1, color)

            if logger:
                logger.log(tid, cls_name, speed_val)

        if TAILGATE_ALERT and len(vehicle_list) >= 2:
            alerts = dist_chk.check_all(vehicle_list)
            dist_chk.draw_alerts(frame, alerts, pixel_centers)

        draw_hud(frame, class_counts, fps_display)

        if SHOW_WINDOW:
            disp = cv2.resize(frame, (int(actual_w*WINDOW_SCALE),
                                      int(actual_h*WINDOW_SCALE))) if WINDOW_SCALE != 1.0 else frame
            cv2.imshow("Traffic Detection  |  Q to quit", disp)

        if writer: writer.write(frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cam.release()
    if writer: writer.release()
    if logger: logger.close()
    cv2.destroyAllWindows()
    print("[Done]")

if __name__ == "__main__":
    main()