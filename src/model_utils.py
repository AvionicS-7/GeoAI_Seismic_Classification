import os
import joblib


def save_model(model, filename="models/seismic_model.pkl"):

    os.makedirs("models", exist_ok=True)

    joblib.dump(model, filename)


def load_model(filename="models/seismic_model.pkl"):

    return joblib.load(filename)