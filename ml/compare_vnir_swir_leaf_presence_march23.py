from pathlib import Path
import pandas as pd

ROOT = Path("dataset/raw")


def find_sample_folders(sensor):
    sensor_root = ROOT / sensor
    folders = {}

    for folder in sensor_root.rglob("*"):
        if not folder.is_dir():
            continue

        if folder.name.endswith(("_G", "_D")):
            if list(folder.glob("*_leaf*.csv")):
                folders[folder.name] = folder

    return folders


def get_leaves(folder):
    return {
        file.stem.replace(folder.name + "_", "")
        for file in folder.glob("*_leaf*.csv")
    }


vnir = find_sample_folders("VNIR")
swir = find_sample_folders("SWIR")

common = sorted(set(vnir) & set(swir))

matches = 0
mismatches = []

for sample in common:
    vnir_leaves = get_leaves(vnir[sample])
    swir_leaves = get_leaves(swir[sample])

    if vnir_leaves == swir_leaves:
        matches += 1
    else:
        mismatches.append(
            (sample, sorted(vnir_leaves), sorted(swir_leaves))
        )

print("=" * 65)
print("VNIR vs SWIR LEAF PRESENCE AUDIT")
print("=" * 65)
print("All VNIR sample folders:", len(vnir))
print("All SWIR sample folders:", len(swir))
print("Common sample folders:", len(common))
print("Matching leaf structures:", matches)
print("Mismatches:", len(mismatches))

for sample, vnir_leaves, swir_leaves in mismatches:
    print("\nSample:", sample)
    print("VNIR:", vnir_leaves)
    print("SWIR:", swir_leaves)

print("\nAudit completed.")