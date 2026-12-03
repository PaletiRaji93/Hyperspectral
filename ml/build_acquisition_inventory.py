
from pathlib import Path
from collections import defaultdict
import re
import csv

ROOT = Path("dataset/raw")
SENSORS = ("VNIR", "SWIR")
OUTPUT = Path("artifacts/acquisition_inventory.csv")

DATE_PATTERN = re.compile(r"\b(20\d{2})[-/](\d{2})[-/](\d{2})\b")
TIME_PATTERN = re.compile(r"\b([01]?\d|2[0-3]):[0-5]\d:[0-5]\d\b")


def read_header(path):
    text = path.read_text(encoding="latin1", errors="replace")

    dates = DATE_PATTERN.findall(text)
    times = TIME_PATTERN.findall(text)

    # Extract the full date and time strings from the header.
    date_match = DATE_PATTERN.search(text)
    time_match = TIME_PATTERN.search(text)

    date = None
    time = None

    if date_match:
        date = "-".join(date_match.groups())

    if time_match:
        time = time_match.group(0)

    return date, time


def get_sample_id(folder):
    return folder.name.strip()


records = []
summary = defaultdict(list)

print("=" * 85)
print("VNIR / SWIR ACQUISITION INVENTORY")
print("=" * 85)

for sensor in SENSORS:
    sensor_root = ROOT / sensor

    if not sensor_root.is_dir():
        raise FileNotFoundError(
            f"Sensor directory not found: {sensor_root}"
        )

    headers = sorted(sensor_root.rglob("*.hdr"))

    print(f"\n{sensor}: {len(headers)} ENVI header files found")

    for header in headers:
        folder = header.parent
        sample_id = get_sample_id(folder)

        date, time = read_header(header)

        annotation_files = sorted(
            folder.glob("*_leaf*.csv")
        )

        leaf_names = [
            file.stem.replace(sample_id + "_", "")
            for file in annotation_files
        ]

        record = {
            "sensor": sensor,
            "sample_id": sample_id,
            "acquisition_date": date or "",
            "acquisition_time": time or "",
            "header_path": str(header),
            "sample_folder": str(folder),
            "annotation_count": len(annotation_files),
            "leaf_ids": ",".join(leaf_names),
        }

        records.append(record)

        if date:
            summary[(sensor, date)].append(record)

print("\n" + "=" * 85)
print("COUNTS GROUPED BY ACTUAL HEADER DATE")
print("=" * 85)

for key in sorted(summary):
    sensor, date = key
    rows = summary[key]

    sample_ids = [row["sample_id"] for row in rows]
    unique_ids = set(sample_ids)

    duplicates = sorted(
        sample_id
        for sample_id in unique_ids
        if sample_ids.count(sample_id) > 1
    )

    print(f"\n{sensor} | {date}")
    print("Header files:", len(rows))
    print("Unique sample IDs:", len(unique_ids))
    print("Duplicate sample IDs:", len(duplicates))

    if duplicates:
        print("Duplicate IDs:", duplicates)

    missing_annotations = [
        row["sample_id"]
        for row in rows
        if row["annotation_count"] == 0
    ]

    print("Folders without leaf annotations:",
          len(missing_annotations))

    if missing_annotations:
        print("Examples:", missing_annotations[:10])

missing_dates = [
    row for row in records
    if not row["acquisition_date"]
]

print("\n" + "=" * 85)
print("FINAL INVENTORY SUMMARY")
print("=" * 85)
print("Total header files:", len(records))
print("Headers without detectable dates:", len(missing_dates))

if missing_dates:
    for row in missing_dates[:10]:
        print("Missing date:", row["header_path"])

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

fieldnames = [
    "sensor",
    "sample_id",
    "acquisition_date",
    "acquisition_time",
    "header_path",
    "sample_folder",
    "annotation_count",
    "leaf_ids",
]

with OUTPUT.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(records)

print("\nInventory saved to:", OUTPUT)
print("Original dataset files were not modified.")
print("\nInventory audit completed.")
