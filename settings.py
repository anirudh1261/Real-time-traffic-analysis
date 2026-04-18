# settings.py
CAMERA_INDEX   = 0
FRAME_WIDTH    = 1280
FRAME_HEIGHT   = 720
TARGET_FPS     = 30

YOLO_MODEL     = "yolov8s.pt"       # YOLOv8 small — fast on CPU, accurate for vehicles
YOLO_CONF      = 0.22               # low threshold — catches distant/small vehicles
YOLO_IOU       = 0.40
# COCO classes: person=0, bicycle=1, car=2, motorcycle=3, bus=5, truck=7
YOLO_CLASSES   = [0, 1, 2, 3, 5, 7]

CALIBRATION_MODE  = False
ROAD_POINTS_PX    = [[200, 400], [1080, 400], [1080, 600], [200, 600]]
ROAD_WIDTH_M      = 3.5
ROAD_HEIGHT_M     = 10.0
SPEED_UNIT        = "kmh"
SPEED_MIN_FRAMES  = 5

SAFE_DISTANCE_M   = 10.0
TAILGATE_ALERT    = True

PLATE_DETECTION   = False
PLATE_MIN_CONF    = 0.6
PLATE_EXPAND_PX   = 6

SAVE_VIDEO        = True
OUTPUT_DIR        = "output"
LOG_CSV           = True
SHOW_WINDOW       = True
WINDOW_SCALE      = 1.0