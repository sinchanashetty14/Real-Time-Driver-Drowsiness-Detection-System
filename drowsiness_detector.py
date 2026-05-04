#!/usr/bin/env python3
"""
Real-Time Driver Drowsiness Detection System
=============================================
Authors: Chetana Srinivas, Disha Karanth, Karthik Prasad M
Institution: RNS Institute of Technology, Bengaluru
Department: CSE (Data Science)
Academic Year: 2025-26
Guide: Ms. Pavithra J
"""

import cv2
import dlib
import numpy as np
import time
import os
import csv
import threading
from datetime import datetime
from collections import deque
from scipy.spatial import distance as dist

# Try importing mediapipe (optional, fallback to dlib only)
try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    print("[INFO] MediaPipe not found. Using dlib only.")

# Try importing audio libraries
try:
    import pygame
    pygame.mixer.init()
    AUDIO_AVAILABLE = True
except ImportError:
    AUDIO_AVAILABLE = False
    print("[WARNING] pygame not found. Audio alerts disabled.")

# ─────────────────────────────────────────────
#  CONFIGURATION / THRESHOLDS
# ─────────────────────────────────────────────
EAR_THRESHOLD        = 0.25   # Below this → eye considered closed
MAR_THRESHOLD        = 0.60   # Above this → yawning detected
EAR_CONSEC_FRAMES    = 20     # Frames EAR must stay low before alert
MAR_CONSEC_FRAMES    = 15     # Frames MAR must stay high before alert
SEVERE_CONSEC_FRAMES = 40     # Frames for severe drowsiness alert

LOG_FILE    = "logs/drowsiness_log.csv"
SNAP_DIR    = "snapshots"
ALARM_SOUND = "sounds/alarm.wav"   # Place your alarm.wav here

# dlib facial landmark indices
# Eye landmarks (0-indexed from dlib 68-point model)
LEFT_EYE_IDX  = list(range(42, 48))
RIGHT_EYE_IDX = list(range(36, 42))
MOUTH_IDX     = list(range(48, 68))


# ─────────────────────────────────────────────
#  EAR  &  MAR  CALCULATIONS
# ─────────────────────────────────────────────
def eye_aspect_ratio(eye):
    """
    Compute Eye Aspect Ratio (EAR).
    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    """
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)


def mouth_aspect_ratio(mouth):
    """
    Compute Mouth Aspect Ratio (MAR).
    Uses landmarks 51,59 / 53,57 / 49,55 from the 68-point model.
    """
    # Vertical distances
    A = dist.euclidean(mouth[2],  mouth[10])   # 51-59 (0-indexed in slice)
    B = dist.euclidean(mouth[4],  mouth[8])    # 53-57
    # Horizontal distance
    C = dist.euclidean(mouth[0],  mouth[6])    # 49-55
    return (A + B) / (2.0 * C)


# ─────────────────────────────────────────────
#  ALERT  SYSTEM
# ─────────────────────────────────────────────
class AlertSystem:
    def __init__(self):
        self._playing = False
        self._lock    = threading.Lock()

    def play(self, severe=False):
        """Play alarm sound in a background thread."""
        with self._lock:
            if self._playing:
                return
            self._playing = True

        def _play():
            try:
                if AUDIO_AVAILABLE and os.path.exists(ALARM_SOUND):
                    pygame.mixer.music.load(ALARM_SOUND)
                    loops = 1 if severe else 0
                    pygame.mixer.music.play(loops)
                    while pygame.mixer.music.get_busy():
                        time.sleep(0.1)
                else:
                    # Fallback: system beep
                    print("\a", end="", flush=True)
                    time.sleep(1.0)
            finally:
                with self._lock:
                    self._playing = False

        threading.Thread(target=_play, daemon=True).start()

    def stop(self):
        if AUDIO_AVAILABLE:
            pygame.mixer.music.stop()
        with self._lock:
            self._playing = False


# ─────────────────────────────────────────────
#  DATA  LOGGER
# ─────────────────────────────────────────────
class DataLogger:
    def __init__(self, filepath=LOG_FILE):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.filepath = filepath
        self._write_header()

    def _write_header(self):
        if not os.path.exists(self.filepath):
            with open(self.filepath, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp", "EAR", "MAR", "alert_type"])

    def log(self, ear, mar, alert_type="none"):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.filepath, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([ts, f"{ear:.4f}", f"{mar:.4f}", alert_type])


# ─────────────────────────────────────────────
#  MAIN  DETECTION  LOOP
# ─────────────────────────────────────────────
def main():
    print("[INFO] Loading facial landmark predictor …")

    # ── Load dlib detector & predictor ──────────────────────────────────
    detector = dlib.get_frontal_face_detector()
    predictor_path = "shape_predictor_68_face_landmarks.dat"

    if not os.path.exists(predictor_path):
        print(f"[ERROR] Predictor file not found: {predictor_path}")
        print("        Download from: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
        print("        Extract and place in the project root directory.")
        return

    predictor = dlib.shape_predictor(predictor_path)
    print("[INFO] Model loaded successfully.")

    # ── Initialise helpers ───────────────────────────────────────────────
    alert_sys = AlertSystem()
    logger    = DataLogger()
    os.makedirs(SNAP_DIR, exist_ok=True)

    # Counters
    ear_counter   = 0
    mar_counter   = 0
    total_frames  = 0
    perclos_window = deque(maxlen=90)   # ~3 seconds at 30 FPS

    # ── Open webcam ──────────────────────────────────────────────────────
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("[INFO] System running. Press 'q' to quit.")
    print(f"       EAR threshold : {EAR_THRESHOLD}")
    print(f"       MAR threshold : {MAR_THRESHOLD}")

    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARNING] Frame capture failed.")
            break

        total_frames += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector(gray, 0)

        # Default values when no face is detected
        ear = 0.0
        mar = 0.0
        status_text  = "No Face Detected"
        status_color = (0, 165, 255)   # Orange

        for face in faces:
            shape = predictor(gray, face)
            coords = np.array([[shape.part(i).x, shape.part(i).y]
                                for i in range(68)])

            # Extract eye & mouth coordinates
            left_eye  = coords[LEFT_EYE_IDX]
            right_eye = coords[RIGHT_EYE_IDX]
            mouth     = coords[MOUTH_IDX]

            # Compute ratios
            left_ear  = eye_aspect_ratio(left_eye)
            right_ear = eye_aspect_ratio(right_eye)
            ear = (left_ear + right_ear) / 2.0
            mar = mouth_aspect_ratio(mouth)

            # Track eye-open/closed for PERCLOS
            perclos_window.append(1 if ear < EAR_THRESHOLD else 0)
            perclos = sum(perclos_window) / len(perclos_window) if perclos_window else 0

            # ── Draw landmarks ───────────────────────────────────────────
            for (x, y) in np.vstack([left_eye, right_eye, mouth]):
                cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

            # Draw convex hulls around eyes and mouth
            for pts in [left_eye, right_eye]:
                hull = cv2.convexHull(pts)
                cv2.drawContours(frame, [hull], -1, (0, 255, 0), 1)
            mouth_hull = cv2.convexHull(mouth)
            cv2.drawContours(frame, [mouth_hull], -1, (0, 255, 0), 1)

            # ── Drowsiness logic ─────────────────────────────────────────
            alert_type = "none"

            # Eye closure check
            if ear < EAR_THRESHOLD:
                ear_counter += 1
            else:
                ear_counter = 0

            # Yawning check
            if mar > MAR_THRESHOLD:
                mar_counter += 1
            else:
                mar_counter = 0

            # Classify state
            if ear_counter >= SEVERE_CONSEC_FRAMES or perclos > 0.5:
                status_text  = "SEVERE DROWSINESS!"
                status_color = (0, 0, 255)
                alert_type   = "severe_drowsiness"
                alert_sys.play(severe=True)
                # Save snapshot
                snap_name = os.path.join(SNAP_DIR,
                    f"severe_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg")
                cv2.imwrite(snap_name, frame)

            elif ear_counter >= EAR_CONSEC_FRAMES:
                status_text  = "DROWSY! Eyes Closed"
                status_color = (0, 0, 255)
                alert_type   = "eye_closure"
                alert_sys.play()

            elif mar_counter >= MAR_CONSEC_FRAMES:
                status_text  = "DROWSY! Yawning"
                status_color = (0, 0, 255)
                alert_type   = "yawning"
                alert_sys.play()

            else:
                status_text  = "Alert"
                status_color = (0, 255, 0)
                alert_sys.stop()

            # Log every 30 frames
            if total_frames % 30 == 0:
                logger.log(ear, mar, alert_type)

        # ── Overlay UI ───────────────────────────────────────────────────
        elapsed = time.time() - start_time
        fps     = total_frames / elapsed if elapsed > 0 else 0

        # Status banner
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], 70), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        cv2.putText(frame, f"Status : {status_text}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        cv2.putText(frame, f"EAR: {ear:.3f}  MAR: {mar:.3f}  FPS: {fps:.1f}",
                    (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        # EAR bar
        bar_x, bar_y, bar_w, bar_h = 10, 90, 140, 15
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                      (80, 80, 80), -1)
        ear_fill = int(np.clip(ear / 0.4, 0, 1) * bar_w)
        bar_col  = (0, 255, 0) if ear >= EAR_THRESHOLD else (0, 0, 255)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + ear_fill, bar_y + bar_h),
                      bar_col, -1)
        cv2.putText(frame, "EAR", (bar_x + bar_w + 5, bar_y + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

        cv2.imshow("Driver Drowsiness Detection | Press Q to Quit", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] System stopped.")
    print(f"[INFO] Log saved to: {LOG_FILE}")


if __name__ == "__main__":
    main()
