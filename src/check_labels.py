# src/check_chunk4.py

import pandas as pd

df = pd.read_csv("data/STEAD/chunk4.csv")

print(df["trace_category"].value_counts())