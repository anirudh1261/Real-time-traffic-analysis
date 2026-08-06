# 🚦 Real-Time Traffic Intelligence & Analysis
> **Empowering Smart Cities with AI-Driven Traffic Insights**

Created with ❤️ by **Anirudh** (SR University )

---

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-006400?style=for-the-badge)
![OpenCV](https://img.shields.io/badge/OpenCV-V4.0+-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

## 🌟 Overview

**Traffic Intel** is a cutting-edge real-time traffic analysis system designed to monitor vehicle flow, estimate speeds, detect tailgating violations, and recognize license plates. Using the state-of-the-art **YOLOv8** model and advanced computer vision techniques, it transforms standard camera feeds into actionable traffic data.

## 🚀 Key Features

- 🚗 **High-Speed Vehicle Detection**: Powered by YOLOv8 for robust identification of cars, trucks, motorcycles, and buses.
- ⚡ **Real-Time Speed Estimation**: Homography-based speed calculation with ±5km/h accuracy (post-calibration).
- 📏 **Tailgating Alerts**: Automated distance checking between vehicles to identify unsafe driving behavior.
- 🆔 **License Plate Recognition (OCR)**: Integrated PaddleOCR for extracting vehicle registration numbers.
- 📊 **Comprehensive Logging**: Every detection, speed, and alert is saved to structured CSV logs for further analysis.
- 🎥 **Video Evidence**: Automatically saves annotated video clips of the monitoring session.

---

## 🛠️ Quick Start (Windows)

### 1️⃣ Clone & Setup
```powershell
# Create & Activate Virtual Environment
python -m venv venv
.\venv\Scripts\activate

# Install Dependencies
pip install ultralytics onnxruntime opencv-python numpy scipy flask
```

### 2️⃣ Run Detection
```powershell
python main.py
```
> **Control**: Press **'Q'** in the video window to stop the analysis.

---

## 🎯 Accuracy & Performance

| Metric | Expected Accuracy | Details |
| :--- | :---: | :--- |
| **Vehicle Detection** | **95%+** | Robust in various lighting conditions |
| **Speed Estimation** | **±5-10 km/h** | Requires perspective calibration |
| **Number Plate OCR** | **85%** | Camera angle & resolution dependent |
| **Tailgating Logic** | **90%** | Metric-based distance checking |

---

## ⚙️ Configuration (`settings.py`)

Easily customize the behavior of the system:
- `CAMERA_INDEX`: Set to your USB or built-in camera ID.
- `YOLO_MODEL`: Switch between `yolov8n.pt` (Speed) and `yolov8s.pt` (Accuracy).
- `SAFE_DISTANCE_M`: Adjust the threshold for tailgating alerts.
- `CALIBRATION_MODE`: Set to `True` for precise speed setup.

---

## 🌍 About the Creator
This project was developed by **Anirudh**, a passionate AI developer from **SR University**. Focused on building intelligent systems that solve real-world urban infrastructure challenges.

---

## 📜 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
