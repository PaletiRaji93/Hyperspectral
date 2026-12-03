
from pathlib import Path
from itertools import combinations
import pandas as pd
import re

ROOT = Path("dataset/raw/SWIR/20210316")

for sample in ["20_D", "20_G"]:
    folder = ROOT / sample
    header_file = folder / f"{sample}.hdr"

    print(f"\n{'=' * 55}")
    print(f"SAMPLE: {sample}")
    print(f"{'=' * 55}")

    if not folder.is_dir():
        print("ERROR: Sample folder not found:", folder)
        continue

    if not header_file.is_file():
        print("ERROR: Header file not found:", header_file)
        continue

    header = header_file.read_text(errors="ignore")

    dimensions = {}

    for key in ["lines", "samples", "bands"]:
        match = re.search(
            rf"(?m)^\s*{key}\s*=\s*(\d+)",
            header
        )

        if not match:
            raise ValueError(f"Could not find {key} in {header_file}")

        dimensions[key] = int(match.group(1))

    print("Header dimensions:", dimensions)

    annotation_files = sorted(folder.glob("*_leaf*.csv"))
    coordinates = {}

    for file in annotation_files:
        leaf = file.stem.rsplit("_", 1)[-1]
        df = pd.read_csv(file, header=None)

        if df.shape[1] != 2:
            raise ValueError(f"Unexpected coordinate columns: {file}")

        if df.isnull().any().any():
            raise ValueError(f"Missing coordinates found: {file}")

        points = set(map(tuple, df.values.tolist()))
        coordinates[leaf] = points

        print(
            f"{file.name}: pixels={len(points)}, "
            f"duplicates={df.duplicated().sum()}"
        )

    print("\nLeaf overlap:")

    for leaf_a, leaf_b in combinations(coordinates, 2):
        overlap = len(coordinates[leaf_a] & coordinates[leaf_b])
        print(f"{leaf_a} vs {leaf_b}: {overlap} pixels")

    print("\nImage boundary validation:")

    for leaf, points in coordinates.items():
        outside = sum(
            not (
                0 <= row < dimensions["lines"]
                and 0 <= col < dimensions["samples"]
            )
            for row, col in points
        )

        print(f"{leaf}: outside image = {outside}")

    print("\nAnnotated leaves:", sorted(coordinates))

print("\nInspection completed.")

