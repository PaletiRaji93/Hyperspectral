from pathlib import Path
import pandas as pd
from statistics import median

ROOT = Path("dataset/raw")
DATE = "20210316"

vnir_root = ROOT / "VNIR" / DATE
swir_root = ROOT / "SWIR" / DATE


def get_leaf_counts(folder):
    result = {}

    for file in folder.glob("*_leaf*.csv"):
        leaf_name = file.stem.replace(folder.name + "_", "")
        result[leaf_name] = len(
            pd.read_csv(file, header=None)
        )

    return result


if not vnir_root.is_dir() or not swir_root.is_dir():
    raise FileNotFoundError(
        "Required VNIR or SWIR date folder is missing."
    )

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

structure_matches = 0
structure_mismatches = []
pixel_ratios = []

for sample in common:
    vnir = get_leaf_counts(vnir_samples[sample])
    swir = get_leaf_counts(swir_samples[sample])

    if set(vnir) == set(swir):
        structure_matches += 1
    else:
        structure_mismatches.append(
            (sample, sorted(vnir), sorted(swir))
        )

    for leaf in sorted(set(vnir) & set(swir)):
        if swir[leaf] > 0:
            pixel_ratios.append(vnir[leaf] / swir[leaf])

print("=" * 65)
print("VNIR vs SWIR LEAF PRESENCE AUDIT")
print("=" * 65)

print("VNIR samples:", len(vnir_samples))
print("SWIR samples:", len(swir_samples))
print("Common samples:", len(common))
print("Matching leaf structures:", structure_matches)
print("Leaf structure mismatches:", len(structure_mismatches))

for sample, vnir_leaves, swir_leaves in structure_mismatches:
    print("\nSample:", sample)
    print("VNIR leaves:", vnir_leaves)
    print("SWIR leaves:", swir_leaves)

if pixel_ratios:
    print("\nVNIR/SWIR annotation pixel-count ratio:")
    print("Compared leaf pairs:", len(pixel_ratios))
    print("Minimum:", round(min(pixel_ratios), 3))
    print("Median:", round(median(pixel_ratios), 3))
    print("Maximum:", round(max(pixel_ratios), 3))

print("\nAudit completed.")