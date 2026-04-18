import numpy as np
import cv2
from collections import defaultdict, deque
from typing import Optional
import time

class SpeedEstimator:
    def __init__(self, road_points_px, road_width_m, road_height_m,
                 unit="kmh", min_frames=5, history_len=10):
        self.unit       = unit
        self.min_frames = min_frames
        scale = 100
        src = np.float32(road_points_px)
        dst = np.float32([
            [0, 0],
            [road_width_m * scale, 0],
            [road_width_m * scale, road_height_m * scale],
            [0, road_height_m * scale],
        ])
        self.H          = cv2.getPerspectiveTransform(src, dst)
        self.px_per_m   = scale
        self.multiplier = 3.6 if unit == "kmh" else 2.237
        self._positions  = defaultdict(lambda: deque(maxlen=history_len))
        self._timestamps = defaultdict(lambda: deque(maxlen=history_len))
        self._speeds     = defaultdict(float)

    def update(self, track_id: int, cx: float, cy: float) -> Optional[float]:
        pt      = np.float32([[[cx, cy]]])
        warped  = cv2.perspectiveTransform(pt, self.H)[0][0]
        real_xy = warped / self.px_per_m
        now = time.monotonic()
        self._positions[track_id].append(real_xy)
        self._timestamps[track_id].append(now)
        if len(self._positions[track_id]) < self.min_frames:
            return None
        pos   = list(self._positions[track_id])
        times = list(self._timestamps[track_id])
        deltas = [np.linalg.norm(pos[i+1] - pos[i]) for i in range(len(pos)-1)]
        dt = times[-1] - times[0]
        if dt < 1e-6:
            return None
        speed = (sum(deltas) / dt) * self.multiplier
        self._speeds[track_id] = round(speed, 1)
        return self._speeds[track_id]

    def get_speed(self, track_id: int) -> Optional[float]:
        return self._speeds.get(track_id)

    def remove(self, track_id: int):
        self._positions.pop(track_id, None)
        self._timestamps.pop(track_id, None)
        self._speeds.pop(track_id, None)

    def draw_roi(self, frame: np.ndarray, color=(0, 255, 100)) -> np.ndarray:
        pts = np.array([
            cv2.perspectiveTransform(
                np.float32([[[x * self.px_per_m, y * self.px_per_m]]]),
                np.linalg.inv(self.H)
            )[0][0]
            for x, y in [(0,0),(1,0),(1,1),(0,1)]
        ], dtype=np.int32)
        cv2.polylines(frame, [pts], True, color, 2)
        return frame
