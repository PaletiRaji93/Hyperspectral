
from pathlib import Path
import pandas as pd

ROOT = Path("dataset/raw")
DATE = "20210316"

vnir_root = ROOT / "VNIR" / DATE
swir_root = ROOT / "SWIR" / DATE


def get_leaf_counts(folder):
    return {
        file.name.replace(folder.name + "_", "").replace(".csv", ""):
        len(pd.read_csv(file, header=None))
        for file in folder.glob("*_leaf*.csv")
    }


if not vnir_root.is_dir() or not swir_root.is_dir():
    raise FileNotFoundError("VNIR or SWIR date folder is missing.")

vnir_samples = {
    folder.name: folder
    for folder in vnir_root.iterdir()
    if folder.is_dir()
}

swir_samples = {
    folder.name: folder
    for folder in swir_root.iterdir()
    if folder.is_dir()
}

common = sorted(set(vnir_samples) & set(swir_samples))

print("=" * 75)
print("VNIR vs SWIR LEAF ANNOTATION COUNT AUDIT")
print("DATE:", DATE)
print("=" * 75)

print("VNIR sample folders:", len(vnir_samples))
print("SWIR sample folders:", len(swir_samples))
print("Common sample folders:", len(common))

mismatches = []

for sample in common:
    vnir = get_leaf_counts(vnir_samples[sample])
    swir = get_leaf_counts(swir_samples[sample])

    if vnir != swir:
        mismatches.append((sample, vnir, swir))

print("\nCount mismatches:", len(mismatches))

for sample, vnir, swir in mismatches:
    print(f"\n{sample}")
    print("VNIR:", vnir)
    print("SWIR:", swir)

print("\nAudit completed.")
