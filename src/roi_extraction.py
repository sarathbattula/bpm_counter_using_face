import cv2
import numpy as np

class ROIExtractor:
    def __init__(self):
        self.left_eye = [33, 133, 160, 159, 158]
        self.right_eye = [362, 382, 381, 380, 374]
        self.forehead = [10, 9, 8, 107]

    def get_points(self, landmarks, indices, w, h):
        pts = []
        for i in indices:
            lm = landmarks[i]
            pts.append((int(lm.x * w), int(lm.y * h)))
        return pts

    def extract_rgb(self, frame, landmarks):   # ✅ FIXED NAME
        h, w, _ = frame.shape

        pts = (
            self.get_points(landmarks, self.left_eye, w, h) +
            self.get_points(landmarks, self.right_eye, w, h) +
            self.get_points(landmarks, self.forehead, w, h)
        )

        mask = np.zeros((h, w), dtype=np.uint8)

        for x, y in pts:
            cv2.circle(mask, (x, y), 10, 255, -1)

        roi = cv2.bitwise_and(frame, frame, mask=mask)
        pixels = roi[mask == 255]

        if len(pixels) == 0:
            return None

        return np.mean(pixels, axis=0)