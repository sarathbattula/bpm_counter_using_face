import numpy as np
from scipy.signal import butter, filtfilt

class HeartRateEstimator:
    def __init__(self, fps=30):
        self.fps = fps

    def bandpass(self, signal):
        b, a = butter(3, [0.7/(self.fps/2), 4.0/(self.fps/2)], btype='band')
        return filtfilt(b, a, signal)

    def compute_bpm(self, signal):
        signal = np.array(signal)
        green = signal[:, 1]

        filtered = self.bandpass(green)

        fft = np.fft.rfft(filtered)
        freqs = np.fft.rfftfreq(len(filtered), d=1/self.fps)

        idx = np.argmax(np.abs(fft))
        bpm = freqs[idx] * 60

        return bpm