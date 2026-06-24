import h5py
import pandas as pd

from features import extract_features

dataset = []

# NOISE
with h5py.File("data/STEAD/chunk1.hdf5", "r") as f:

    noise_group = f["data"]

    noise_keys = list(noise_group.keys())[:5000]

    for i, key in enumerate(noise_keys):

        waveform = noise_group[key][:]

        features = extract_features(waveform)

        features.append(0)

        dataset.append(features)

        if i % 500 == 0:
            print("Noise:", i)

# EARTHQUAKE
with h5py.File("data/STEAD/chunk4.hdf5", "r") as f:

    eq_group = f["data"]

    eq_keys = list(eq_group.keys())[:5000]

    for i, key in enumerate(eq_keys):

        waveform = eq_group[key][:]

        features = extract_features(waveform)

        features.append(1)

        dataset.append(features)

        if i % 500 == 0:
            print("Earthquake:", i)

columns = [
    "mean",
    "std",
    "max",
    "min",
    "peak_to_peak",
    "rms",
    "energy",
    "zero_crossings",
    "skew",
    "kurtosis",
    "dominant_freq",
    "spectral_centroid",
    "label"
]

df = pd.DataFrame(dataset, columns=columns)

df.to_csv(
    "data/processed/stead_ml_dataset.csv",
    index=False
)

print(df.shape)
print("Dataset Saved")