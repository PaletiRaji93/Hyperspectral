
from pathlib import Path
import pandas as pd

ROOT = Path("dataset")

target_files = [
    "13_G_leaf1.csv",
    "13_G_leaf2.csv"
]

print("=" * 65)
print("TERRASPECTRA - LEAF COORDINATE INSPECTION")
print("=" * 65)

for filename in target_files:

    matches = list(ROOT.rglob(filename))

    if not matches:
        print(f"\nFile not found: {filename}")
        continue

    for filepath in matches:

        print("\n" + "=" * 65)
        print("FILE:", filepath)
        print("=" * 65)

        df = pd.read_csv(filepath)

        print("\nShape:", df.shape)
        print("\nColumns:")
        print(df.columns.tolist())

        print("\nFirst 10 rows:")
        print(df.head(10).to_string(index=False))

        print("\nData types:")
        print(df.dtypes)

        print("\nNumerical statistics:")
        print(df.describe().to_string())

        print("\nMissing values:")
        print(df.isnull().sum())

print("\nInspection completed.")
