import numpy as np
from scipy.stats import skew, kurtosis
from scipy.fft import fft

def extract_features(waveform):

    signal = waveform[:, 0]

    mean = np.mean(signal)
    std = np.std(signal)
    maximum = np.max(signal)
    minimum = np.min(signal)

    peak_to_peak = np.ptp(signal)

    rms = np.sqrt(np.mean(signal**2))

    energy = np.sum(signal**2)

    zero_crossings = np.sum(np.diff(np.sign(signal)) != 0)

    signal_skew = skew(signal)

    signal_kurtosis = kurtosis(signal)

    fft_values = np.abs(fft(signal))

    dominant_freq = np.argmax(fft_values)

    spectral_centroid = (
        np.sum(np.arange(len(fft_values)) * fft_values)
        / np.sum(fft_values)
    )

    return [
        mean,
        std,
        maximum,
        minimum,
        peak_to_peak,
        rms,
        energy,
        zero_crossings,
        signal_skew,
        signal_kurtosis,
        dominant_freq,
        spectral_centroid
    ]