# YOLO Traffic Monitor 🚗

A real-time vehicle detection and traffic monitoring project built using **Python, YOLOv8, and OpenCV**. The system detects vehicles in images and recorded videos, tracks them, counts vehicles, and estimates traffic density.

## 🚀 Features

- Vehicle detection using YOLOv8.
- Image-based vehicle detection.
- Recorded video vehicle detection.
- Vehicle tracking using ByteTrack.
- Unique vehicle ID tracking.
- Vehicle counting by category:
  - Cars
  - Buses
  - Trucks
  - Motorcycles
  - Bicycles
- Moving average vehicle count.
- Traffic density estimation: LOW, MEDIUM, HIGH.
- OpenCV-based monitoring dashboard.

## 🛠️ Technologies Used

- Python
- YOLOv8 (Ultralytics)
- OpenCV
- ByteTrack
- NumPy

## 📁 Project Structure

```text
YOLO-Traffic-Monitor/
│
├── images/
│   └── traffic image.jpg
│
├── screenshots/
│   └── image_detection.png
│
├── main.py
├── requirements.txt
└── .gitignore
```

## ⚙️ Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/kayal2008/YOLO-Traffic-Monitor.git
```

**2. Navigate to the project folder**

```bash
cd YOLO-Traffic-Monitor
```

**3. Create a virtual environment**

```bash
python -m venv .venv
```

**4. Activate the virtual environment**

Windows:

```bash
.venv\Scripts\activate
```

**5. Install dependencies**

```bash
pip install -r requirements.txt
```

**6. Run the project**

```bash
python main.py
```

The YOLOv8 model will be downloaded automatically when required.

## 📸 Image Detection Output

![Vehicle Detection](screenshots/image_detection.png)

## 🎥 Project Demo

Watch the complete project demonstration:

[▶️ YOLO Traffic Monitor – Demo Video](https://youtu.be/ntx_rLm8ODc)

## 📌 Future Improvements

- Vehicle speed estimation.
- Real-time traffic monitoring using live camera feeds.
- Improved traffic density estimation using road occupancy.

## 👩‍💻 Author

**Kayalvizhi K.**

- GitHub: [@kayal2008](https://github.com/kayal2008)
- LinkedIn: [Kayalvizhi](https://linkedin.com/in/kayalvizhi01/)

---

*Built as a learning project to explore computer vision and object tracking using YOLOv8.*
