
from pathlib import Path
import pandas as pd
import re

ROOT = Path("dataset/raw")

for sensor in ["VNIR", "SWIR"]:
    sensor_root = ROOT / sensor

    print("\n" + "=" * 65)
    print(f"{sensor} - POT 20 ACQUISITION INSPECTION")
    print("=" * 65)

    if not sensor_root.is_dir():
        print("ERROR: Sensor folder not found:", sensor_root)
        continue

    for sample in ["20_D", "20_G"]:
        matches = sorted(
            sensor_root.rglob(f"{sample}.hdr")
        )

        print(f"\nSample: {sample}")

        if not matches:
            print("Header not found.")
            continue

        for header_file in matches:
            folder = header_file.parent
            header = header_file.read_text(errors="ignore")

            def get_value(pattern):
                match = re.search(pattern, header, re.I | re.M)
                return match.group(1).strip() if match else "NOT FOUND"

            print("Folder:", folder)
            print("Acquisition date:", get_value(r"^\s*acquisition date\s*=\s*(.+)$"))
            print("Acquisition time:", get_value(r"^\s*acquisition start time\s*=\s*(.+)$"))

            annotations = sorted(folder.glob("*_leaf*.csv"))
            print("Annotation files:", len(annotations))

            for file in annotations:
                df = pd.read_csv(file, header=None)
                print(f"  {file.name}: {len(df)} pixels")

print("\nInspection completed.")
