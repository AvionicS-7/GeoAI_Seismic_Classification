import pandas as pd
import joblib
import matplotlib.pyplot as plt

df = pd.read_csv(
    "data/processed/stead_ml_dataset.csv"
)

X = df.drop("label", axis=1)

model = joblib.load(
    "models/rf_stead.pkl"
)

importance = model.feature_importances_

plt.figure(figsize=(10,5))

plt.bar(
    X.columns,
    importance
)

plt.xticks(rotation=45)

plt.title(
    "Feature Importance - Random Forest"
)

plt.tight_layout()

plt.savefig(
    "reports/feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Feature Importance Saved")