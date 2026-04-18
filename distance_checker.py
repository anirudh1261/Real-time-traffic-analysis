# distance_checker.py
# Only draws distance alerts between vehicles in the SAME lane (same x-zone)
import numpy as np
import cv2
from typing import List, Dict


class DistanceChecker:
    def __init__(self, road_points_px, road_width_m, road_height_m, safe_distance_m=10.0):
        self.safe_distance_m = safe_distance_m
        scale = 100
        src = np.float32(road_points_px)
        dst = np.float32([
            [0,                    0],
            [road_width_m * scale, 0],
            [road_width_m * scale, road_height_m * scale],
            [0,                    road_height_m * scale],
        ])
        self.H        = cv2.getPerspectiveTransform(src, dst)
        self.px_per_m = scale

    def _to_world(self, cx: float, cy: float) -> np.ndarray:
        pt     = np.float32([[[cx, cy]]])
        warped = cv2.perspectiveTransform(pt, self.H)[0][0]
        return warped / self.px_per_m   # metres

    def check_all(self, vehicles: List[Dict]) -> List[Dict]:
        world = {v["track_id"]: self._to_world(v["cx"], v["cy"]) for v in vehicles}

        # Build a pixel-cx lookup for lane grouping
        px_cx = {v["track_id"]: v["cx"] for v in vehicles}

        ids    = list(world.keys())
        alerts = []
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = ids[i], ids[j]

                # ── Same-lane filter ─────────────────────────────────────────
                # Only flag pairs whose pixel X-centres are within ~120px
                # (roughly one lane width in perspective). This stops cross-lane
                # red lines between vehicles in different lanes.
                if abs(px_cx[a] - px_cx[b]) > 120:
                    continue

                dist = float(np.linalg.norm(world[a] - world[b]))
                alerts.append({
                    "id_a":       a,
                    "id_b":       b,
                    "distance_m": round(dist, 2),
                    "danger":     dist < self.safe_distance_m,
                })
        return alerts

    def draw_alerts(self, frame: np.ndarray, alerts: List[Dict],
                    vehicle_positions: dict) -> np.ndarray:
        for alert in alerts:
            if not alert["danger"]:
                continue
            a, b = alert["id_a"], alert["id_b"]
            if a not in vehicle_positions or b not in vehicle_positions:
                continue
            p1 = tuple(map(int, vehicle_positions[a]))
            p2 = tuple(map(int, vehicle_positions[b]))
            cv2.line(frame, p1, p2, (0, 0, 255), 2)
            mx, my = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
            cv2.putText(frame, f"{alert['distance_m']:.1f}m",
                        (mx, my - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        return frame