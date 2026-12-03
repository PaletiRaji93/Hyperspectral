
from pathlib import Path
import csv
import re
from collections import Counter

INVENTORY_PATH = Path("artifacts/acquisition_inventory.csv")
LABEL_PATH = Path("dataset/metadata/Data annotation/Data_description.csv")
OUTPUT_PATH = Path("artifacts/master_dataset_manifest.csv")


def clean(value):
    return (value or "").strip().replace("\ufeff", "")


def read_leaf_labels(path):
    if not path.is_file():
        raise FileNotFoundError(f"Official label file not found: {path}")

    with path.open("r", encoding="cp1252", newline="") as file:
        rows = list(csv.reader(file, delimiter=";"))

    if len(rows) < 4:
        raise ValueError("Data_description.csv does not contain expected data rows.")

    headers = [clean(value) for value in rows[2]]
    required = [
        "Pot [1]", "Side [2]", "Leaf [3]",
        "Genotype [4]", "Treatment [5]", "Confidence level [6]",
    ]

    missing = [name for name in required if name not in headers]
    if missing:
        raise ValueError(f"Required label columns are missing: {missing}")

    indexes = {name: headers.index(name) for name in required}
    labels = {}

    for line_number, row in enumerate(rows[3:], start=4):
        if not row or not any(clean(value) for value in row):
            continue

        def get(name):
            index = indexes[name]
            return clean(row[index]) if index < len(row) else ""

        pot_text = get("Pot [1]")
        side = get("Side [2]").upper()
        leaf_text = get("Leaf [3]")

        if not pot_text or not side or not leaf_text:
            continue

        if not pot_text.isdigit() or not leaf_text.isdigit():
            raise ValueError(
                f"Invalid pot/leaf value in label file at row {line_number}: {row}"
            )

        key = (int(pot_text), side, int(leaf_text))

        if key in labels:
            raise ValueError(
                f"Duplicate official leaf label for pot/side/leaf {key}"
            )

        labels[key] = {
            "genotype": get("Genotype [4]"),
            "treatment": get("Treatment [5]"),
            "confidence_level": get("Confidence level [6]"),
        }

    return labels


def parse_sample_id(sample_id):
    match = re.fullmatch(r"(\d{1,2})_([GD])", sample_id.strip(), re.IGNORECASE)
    if not match:
        raise ValueError(f"Unexpected sample folder name: {sample_id}")

    return int(match.group(1)), match.group(2).upper()


def parse_leaf_ids(value):
    leaf_ids = []
    for item in clean(value).split(","):
        item = item.strip()
        if not item:
            continue

        match = re.fullmatch(r"leaf(\d+)", item, re.IGNORECASE)
        if not match:
            raise ValueError(f"Unexpected leaf annotation name: {item}")

        leaf_ids.append(int(match.group(1)))

    if len(leaf_ids) != len(set(leaf_ids)):
        raise ValueError(f"Duplicate leaf IDs in inventory: {value}")

    return sorted(leaf_ids)


def main():
    if not INVENTORY_PATH.is_file():
        raise FileNotFoundError(
            f"Run the acquisition inventory script first: {INVENTORY_PATH}"
        )

    labels = read_leaf_labels(LABEL_PATH)

    with INVENTORY_PATH.open("r", encoding="utf-8-sig", newline="") as file:
        inventory = list(csv.DictReader(file))

    if not inventory:
        raise ValueError("The acquisition inventory is empty.")

    output_rows = []
    missing_labels = []
    sensor_date_counts = Counter()

    for record in inventory:
        sensor = clean(record["sensor"])
        sample_id = clean(record["sample_id"])
        acquisition_date = clean(record["acquisition_date"])
        acquisition_time = clean(record["acquisition_time"])
        folder = Path(record["sample_folder"])

        pot, side = parse_sample_id(sample_id)
        leaf_ids = parse_leaf_ids(record["leaf_ids"])

        if not leaf_ids:
            raise ValueError(
                f"No leaf annotations listed for {sensor} sample {sample_id}"
            )

        for leaf in leaf_ids:
            key = (pot, side, leaf)
            official = labels.get(key)

            if official is None:
                missing_labels.append((sensor, acquisition_date, sample_id, leaf))
                official = {
                    "genotype": "",
                    "treatment": "",
                    "confidence_level": "",
                }
                label_status = "MISSING_OFFICIAL_LABEL"
            else:
                label_status = "MATCHED"

            annotation_path = folder / f"{sample_id}_leaf{leaf}.csv"

            if not annotation_path.is_file():
                raise FileNotFoundError(
                    f"Annotation file listed in inventory but not found: "
                    f"{annotation_path}"
                )

            output_rows.append({
                "sensor": sensor,
                "acquisition_date": acquisition_date,
                "acquisition_time": acquisition_time,
                "sample_id": sample_id,
                "pot": pot,
                "side": side,
                "leaf": leaf,
                "group_id": f"pot_{pot:02d}",
                "genotype": official["genotype"],
                "treatment": official["treatment"],
                "confidence_level": official["confidence_level"],
                "label_status": label_status,
                "annotation_path": str(annotation_path),
                "header_path": clean(record["header_path"]),
            })

            sensor_date_counts[(sensor, acquisition_date)] += 1

    keys = [
        (
            row["sensor"],
            row["acquisition_date"],
            row["sample_id"],
            row["leaf"],
        )
        for row in output_rows
    ]

    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate sensor/date/sample/leaf rows found.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(output_rows[0].keys())
    with OUTPUT_PATH.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    print("=" * 75)
    print("MASTER DATASET MANIFEST AUDIT")
    print("=" * 75)
    print("Acquisition records:", len(inventory))
    print("Official leaf-label records:", len(labels))
    print("Manifest rows:", len(output_rows))
    print("Unique pots:", len({row["pot"] for row in output_rows}))
    print("Unique pot-level groups:", len({row["group_id"] for row in output_rows}))
    print("Duplicate manifest keys:", len(keys) - len(set(keys)))
    print("Missing official label matches:", len(missing_labels))

    print("\nLeaf rows by sensor and acquisition date:")
    for key in sorted(sensor_date_counts):
        print(f"{key[0]} | {key[1]}: {sensor_date_counts[key]}")

    if missing_labels:
        print("\nFirst missing official label matches:")
        for item in missing_labels[:15]:
            print(item)

    treatments = Counter(
        row["treatment"] for row in output_rows if row["treatment"]
    )
    confidence = Counter(
        row["confidence_level"]
        for row in output_rows
        if row["confidence_level"]
    )

    print("\nTreatment counts (acquisition-leaf rows):")
    for name, count in sorted(treatments.items()):
        print(f"{name}: {count}")

    print("\nConfidence-level counts (acquisition-leaf rows):")
    for name, count in sorted(confidence.items()):
        print(f"{name}: {count}")

    print("\nManifest saved to:", OUTPUT_PATH)
    print("Original dataset and metadata files were not modified.")

    if missing_labels:
        print("\nAUDIT STATUS: REVIEW REQUIRED — some official labels did not match.")
    else:
        print("\nAUDIT STATUS: ALL MANIFEST LEAVES MATCHED OFFICIAL LABELS.")


if __name__ == "__main__":
    main()
