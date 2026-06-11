import cv2
import numpy as np
import matplotlib.pyplot as plt

from src.camera import start_camera
from src.face_detection import FaceDetector
from src.roi_extraction import ROIExtractor
from src.heart_rate import HeartRateEstimator

# -------------------------
# INIT
# -------------------------
cap = start_camera()
detector = FaceDetector()
roi = ROIExtractor()
hr = HeartRateEstimator(fps=30)

signal = []
bpm_history = []

frame_count = 0
MAX_SIGNAL = 150

# -------------------------
# GRAPH SETUP (clean UI)
# -------------------------
plt.ion()
fig, ax = plt.subplots()
fig.patch.set_facecolor('#111111')
ax.set_facecolor('#1c1c1c')

while True:
    ret, frame = cap.read()
    if not ret:
        break

    landmarks = detector.get_landmarks(frame)

    if landmarks:
        h, w, _ = frame.shape

        # -------------------------
        # GREEN FACE DOTS
        # -------------------------
        for lm in landmarks:
            x = int(lm.x * w)
            y = int(lm.y * h)
            cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)

        # -------------------------
        # SIGNAL EXTRACTION
        # -------------------------
        rgb = roi.extract_rgb(frame, landmarks)

        if rgb is not None:
            signal.append(rgb)

            if len(signal) > MAX_SIGNAL:
                signal.pop(0)

            frame_count += 1

            # -------------------------
            # BPM COMPUTATION
            # -------------------------
            if len(signal) > 100 and frame_count % 10 == 0:
                bpm = hr.compute_bpm(signal[-100:])

                bpm_history.append(bpm)
                if len(bpm_history) > 10:
                    bpm_history.pop(0)

                stable_bpm = sum(bpm_history) / len(bpm_history)

                # -------------------------
                # DISPLAY BPM
                # -------------------------
                cv2.putText(
                    frame,
                    f"BPM: {int(stable_bpm)}",
                    (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2
                )

                # -------------------------
                # CLEAN GRAPH (NO FLICKER STYLE)
                # -------------------------
                ax.clear()

                ax.plot(
                    bpm_history,
                    color='red',
                    linewidth=2,
                    marker='o',
                    markersize=5
                )

                ax.set_title("Heart Rate (BPM)", color='white', fontweight='bold')
                ax.set_ylim(40, 120)
                ax.set_xlabel("Time", color='white')
                ax.set_ylabel("BPM", color='white')
                ax.grid(True, linestyle='--', alpha=0.4)

                ax.tick_params(colors='white')

                plt.pause(0.01)

    # -------------------------
    # SHOW CAMERA FEED
    # -------------------------
    cv2.imshow("rPPG Heart Rate Monitor", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -------------------------
# CLEAN EXIT
# -------------------------
cap.release()
cv2.destroyAllWindows()
plt.ioff()
plt.show()