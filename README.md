# 🚗 Real-Time Driver Drowsiness Detection System

> A mini-project submitted in partial fulfillment of the **Bachelor of Engineering** in CSE (Data Science)  
> **RNS Institute of Technology**, Bengaluru – 2025-26  
> **Guide:** Ms. Pavithra J, Assistant Professor

---

## 👥 Team Members

| Name | USN |
|---|---|
| Chetana Srinivas | 1RN23CD022 |
| Disha Karanth | 1RN23CD030 |
| Karthik Prasad M | 1RN23CD130 |

---

## 📌 About the Project

Driver drowsiness is one of the leading causes of road accidents worldwide. This project presents a **Real-Time Driver Drowsiness Detection System** using a laptop's built-in webcam and computer vision techniques — no external hardware required.

The system continuously monitors the driver's facial behaviour and detects signs of fatigue using:

- **Eye Aspect Ratio (EAR)** – detects prolonged eye closure and slow blinking
- **Mouth Aspect Ratio (MAR)** – detects yawning
- **PERCLOS** – percentage of eye closure over a sliding time window

When drowsiness is detected, an **audio alarm** is triggered immediately through the system speaker.

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.8+ |
| Face Detection | dlib (HOG-based) |
| Landmark Detection | dlib 68-point model / MediaPipe |
| Image Processing | OpenCV |
| Numerical Ops | NumPy, SciPy |
| Audio Alert | Pygame |
| Data Logging | CSV / Pandas |

---

## 📁 Project Structure

```
drowsiness-detection/
├── drowsiness_detector.py        # Main detection script
├── EAR.py                        # Eye Aspect Ratio module
├── MAR.py                        # Mouth Aspect Ratio module
├── HeadPose.py                   # Head tilt detection module
├── requirements.txt              # Python dependencies
├── sounds/
│   └── alarm.wav                 # Alert sound (add your own)
├── logs/
│   └── drowsiness_log.csv        # Auto-generated session logs
├── snapshots/                    # Auto-saved on severe drowsiness
└── README.md
```

---

## ⚙️ Setup Instructions

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/drowsiness-detection.git
cd drowsiness-detection
```

### 2. Create a Virtual Environment (Recommended)
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

> **Note:** Installing `dlib` may require CMake. On Windows, install [CMake](https://cmake.org/download/) first. On Ubuntu: `sudo apt-get install cmake`.

### 4. Download the dlib Facial Landmark Model
Download the pre-trained shape predictor:

🔗 [shape_predictor_68_face_landmarks.dat.bz2](http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2)

Extract the `.dat` file and place it in the **project root directory**.

```
drowsiness-detection/
└── shape_predictor_68_face_landmarks.dat   ← here
```

### 5. Add an Alarm Sound
Place any `.wav` alarm file at:
```
sounds/alarm.wav
```
Free alarm sounds: [freesound.org](https://freesound.org)

### 6. Run the System
```bash
python drowsiness_detector.py
```

Press **`q`** to quit.

---

## 📊 How It Works

```
Start Camera
    ↓
Capture Video Frame
    ↓
Detect Face (dlib HOG)
    ↓
Extract 68 Facial Landmarks
    ↓
Calculate EAR & MAR
    ↓
Drowsiness? ──No──→ Continue Monitoring
    │ Yes
    ↓
Trigger Audio Alert + Log Event
```

### Thresholds Used

| Parameter | Threshold | Meaning |
|---|---|---|
| EAR | < 0.25 | Eye considered closed |
| EAR frames | ≥ 20 consecutive | Mild drowsiness alert |
| EAR frames | ≥ 40 consecutive | Severe drowsiness alert |
| MAR | > 0.60 | Yawning detected |
| PERCLOS | > 50% | High eye-closure ratio |

---

## 📈 Results

- Average frame rate: **18–25 FPS** on a standard laptop
- EAR range (eyes open): **0.25 – 0.30**
- EAR range (eyes closed): **< 0.20**
- MAR threshold for yawn: **> 0.60**
- Performs well in **normal indoor lighting**

---

## ⚠️ Known Limitations

- Reduced accuracy in very low-light conditions
- Sunglasses/masks block landmark detection
- Rapid head movement may affect EAR/MAR accuracy

---

## 🔮 Future Scope

- Integrate **CNN / deep learning models** for better accuracy
- Add **multi-modal sensing** (heart rate, steering pattern)
- **Predictive analytics** to anticipate drowsiness early
- Integration with **vehicle braking / ADAS systems**
- Cloud-based monitoring for fleet management

---

## 📚 References

1. Mandal et al. (2019). *Real-Time Driver Drowsiness Detection Using Eye Blink Pattern.* IEEE Transactions on Intelligent Transportation Systems.
2. Zhao et al. (2021). *Multi-feature Driver Drowsiness Detection Using Yawning and Eye Closure.* IJCV.
3. Kumar & Verma (2022). *Driver Monitoring System Using Machine Learning Approaches.* Journal of Transportation Safety & Security.
4. Soukupová & Čech (2016). *Real-Time Eye Blink Detection Using Facial Landmarks.* Czech Technical University.

---

## 📄 License

This project is developed for academic purposes under **VTU** guidelines.
```
MIT License – free to use, modify, and distribute with attribution.
```
