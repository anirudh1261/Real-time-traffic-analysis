# ─────────────────────────────────────────────
#  utils/calibrator.py
#  Interactive tool to pick the 4 road points
#  needed for perspective calibration.
#
#  Run standalone:  python utils/calibrator.py
# ─────────────────────────────────────────────

import cv2
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config.settings import CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT

points = []
frame_copy = None


def _on_click(event, x, y, flags, param):
    global points, frame_copy
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
        points.append([x, y])
        cv2.circle(frame_copy, (x, y), 6, (0, 255, 0), -1)
        cv2.putText(frame_copy, str(len(points)), (x + 8, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        if len(points) == 4:
            pts = np.array(points, dtype=np.int32)
            cv2.polylines(frame_copy, [pts], True, (0, 200, 255), 2)
        cv2.imshow("Calibrator", frame_copy)


def run():
    global frame_copy, points

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    print("\n── Calibration Tool ──────────────────────────────")
    print("  • A live frame will appear.")
    print("  • Click 4 corners of a road rectangle in ORDER:")
    print("    top-left → top-right → bottom-right → bottom-left")
    print("  • Press SPACE to capture the frame first, then click.")
    print("  • Press Q to quit without saving.\n")

    cv2.namedWindow("Calibrator")
    cv2.setMouseCallback("Calibrator", _on_click)

    frozen = False
    while True:
        if not frozen:
            ret, frame = cap.read()
            if not ret:
                print("Cannot read from camera.")
                break
            display = frame.copy()
            cv2.putText(display, "Press SPACE to freeze and click points",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.imshow("Calibrator", display)
        else:
            cv2.imshow("Calibrator", frame_copy)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" ") and not frozen:
            frame_copy = frame.copy()
            frozen = True
            points = []
            print("Frame frozen. Click 4 road corner points.")
        elif key == ord("r"):
            frozen = False
            points = []
            print("Reset — live feed restored.")
        elif key == ord("q"):
            break

        if len(points) == 4:
            print("\n── Calibration result ────────────────────────────")
            print(f"  ROAD_POINTS_PX = {points}")
            print("\n  Now measure the REAL size of the rectangle you marked:")
            try:
                w = float(input("  Road width  (metres, e.g. 3.5): "))
                h = float(input("  Road height (metres, e.g. 10.0): "))
            except ValueError:
                w, h = 3.5, 10.0

            print("\n  ✅ Paste into config/settings.py:")
            print(f"     ROAD_POINTS_PX = {points}")
            print(f"     ROAD_WIDTH_M   = {w}")
            print(f"     ROAD_HEIGHT_M  = {h}")
            print("     CALIBRATION_MODE = False\n")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run()
