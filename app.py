from flask import Flask, render_template, Response, jsonify
import cv2
import numpy as np

app = Flask(__name__)

cap = cv2.VideoCapture(0)

signal = []
bpm_history = []
latest_bpm = 0

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def extract_signal(frame):
    # simple stable signal (green channel mean)
    return float(np.mean(frame[:, :, 1]))

def generate_frames():
    global signal, latest_bpm, bpm_history

    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

            roi = frame[y:y+h, x:x+w]

            if roi.size != 0:
                value = extract_signal(roi)
                signal.append(value)

                if len(signal) > 200:
                    signal.pop(0)

        frame_count += 1

        # simple BPM estimation (fake but stable baseline)
        if len(signal) > 50 and frame_count % 10 == 0:
            window = np.array(signal[-50:])
            window = window - np.mean(window)

            fft = np.abs(np.fft.rfft(window))
            freq = np.fft.rfftfreq(len(window), d=1/30)

            if len(fft) > 1:
                peak = np.argmax(fft[1:]) + 1
                bpm = freq[peak] * 60

                if 40 < bpm < 180:
                    bpm_history.append(bpm)

                if len(bpm_history) > 10:
                    bpm_history.pop(0)

                if bpm_history:
                    latest_bpm = int(np.mean(bpm_history))

        cv2.putText(frame, f"BPM: {latest_bpm}", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        _, buffer = cv2.imencode(".jpg", frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/bpm")
def bpm():
    return jsonify({"bpm": latest_bpm})

@app.route("/signal")
def get_signal():
    return jsonify(signal[-120:])

if __name__ == "__main__":
    app.run(debug=True, threaded=True)