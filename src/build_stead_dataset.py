import h5py
import pandas as pd
import numpy as np
from scipy.fft import fft

# -------------------------
# Feature Extraction
# -------------------------

def extract_features(signal):

    peak_amplitude = np.max(np.abs(signal))

    rms_amplitude = np.sqrt(np.mean(signal**2))

    zero_crossings = np.sum(np.diff(np.sign(signal)) != 0)

    fft_values = np.abs(fft(signal))

    dominant_frequency = np.argmax(fft_values)

    spectral_energy = np.sum(fft_values**2)

    return [
        peak_amplitude,
        rms_amplitude,
        zero_crossings,
        dominant_frequency,
        spectral_energy
    ]


dataset = []

# =========================
# NOISE DATA (Chunk 1)
# =========================

print("Loading Noise Traces...")

noise_file = h5py.File("data/STEAD/chunk1.hdf5", "r")

noise_group = noise_file["data"]

noise_keys = list(noise_group.keys())[:5000]

for i, key in enumerate(noise_keys):

    waveform = noise_group[key][:]

    vertical_component = waveform[:,0]

    features = extract_features(vertical_component)

    features.append(0)

    dataset.append(features)

    if i % 500 == 0:
        print(f"Noise {i}/5000")


noise_file.close()


# =========================
# EARTHQUAKE DATA (Chunk 4)
# =========================

print("\nLoading Earthquake Traces...")

eq_file = h5py.File("data/STEAD/chunk4.hdf5", "r")

eq_group = eq_file["data"]

eq_keys = list(eq_group.keys())[:5000]

for i, key in enumerate(eq_keys):

    waveform = eq_group[key][:]

    vertical_component = waveform[:,0]

    features = extract_features(vertical_component)

    features.append(1)

    dataset.append(features)

    if i % 500 == 0:
        print(f"Earthquake {i}/5000")


eq_file.close()

# =========================
# Save Dataset
# =========================

columns = [
    "peak_amplitude",
    "rms_amplitude",
    "zero_crossings",
    "dominant_frequency",
    "spectral_energy",
    "label"
]

df = pd.DataFrame(dataset, columns=columns)

print("\nDataset Shape:")
print(df.shape)

df.to_csv(
    "data/processed/stead_ml_dataset.csv",
    index=False
)

print("\nSaved Successfully")