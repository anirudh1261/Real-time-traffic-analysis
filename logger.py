# ─────────────────────────────────────────────
#  utils/logger.py
#  Logs detections to a CSV file.
# ─────────────────────────────────────────────

import csv
import os
from datetime import datetime


class DetectionLogger:
    def __init__(self, output_dir: str):
        os.makedirs(output_dir, exist_ok=True)
        ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(output_dir, f"log_{ts}.csv")
        self._file   = open(self.path, "w", newline="")
        self._writer = csv.DictWriter(
            self._file,
            fieldnames=["timestamp", "track_id", "class", "speed_kmh",
                        "plate_text", "plate_conf", "distance_alert"],
        )
        self._writer.writeheader()
        print(f"[Logger] Writing to {self.path}")

    def log(self, track_id, cls_name, speed, plate_text="", plate_conf=0.0, distance_alert=False):
        self._writer.writerow({
            "timestamp":      datetime.now().isoformat(timespec="milliseconds"),
            "track_id":       track_id,
            "class":          cls_name,
            "speed_kmh":      speed if speed is not None else "",
            "plate_text":     plate_text,
            "plate_conf":     plate_conf,
            "distance_alert": distance_alert,
        })
        self._file.flush()

    def close(self):
        self._file.close()
