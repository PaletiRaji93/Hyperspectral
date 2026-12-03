
from pathlib import Path
import csv
from collections import Counter, defaultdict

INPUT_PATH = Path("artifacts/master_dataset_manifest.csv")
LABELED_PATH = Path("artifacts/validated_supervised_manifest.csv")
UNLABELED_PATH = Path("artifacts/unlabeled_manifest_records.csv")

LABEL_FIELDS = ("genotype", "treatment", "confidence_level")
ALLOWED_TREATMENTS = {"Infected", "Non-infected"}
ALLOWED_CONFIDENCE = {"1", "2"}


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"Refusing to create an empty output: {path}")

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    rows = read_csv(INPUT_PATH)

    if not rows:
        raise ValueError("Master manifest contains no records.")

    labeled = []
    unlabeled = []
    physical_leaf_labels = defaultdict(set)
    duplicate_keys = set()
    seen_keys = set()
    invalid_rows = []

    for row in rows:
        identity = (
            row["pot"],
            row["side"],
            row["leaf"],
        )

        record_key = (
            row["sensor"],
            row["acquisition_date"],
            row["sample_id"],
            row["leaf"],
        )

        if record_key in seen_keys:
            duplicate_keys.add(record_key)
        seen_keys.add(record_key)

        status = row["label_status"]

        if status == "MATCHED":
            if not all(row[field].strip() for field in LABEL_FIELDS):
                invalid_rows.append((record_key, "Matched row has empty label fields"))
                continue

            if row["treatment"] not in ALLOWED_TREATMENTS:
                invalid_rows.append((record_key, "Unexpected treatment value"))
                continue

            if row["confidence_level"] not in ALLOWED_CONFIDENCE:
                invalid_rows.append((record_key, "Unexpected confidence value"))
                continue

            physical_leaf_labels[identity].add(
                tuple(row[field].strip() for field in LABEL_FIELDS)
            )
            labeled.append(row)

        elif status == "MISSING_OFFICIAL_LABEL":
            if any(row[field].strip() for field in LABEL_FIELDS):
                invalid_rows.append(
                    (record_key, "Unlabelled row contains label values")
                )
                continue

            unlabeled.append(row)

        else:
            invalid_rows.append((record_key, f"Unexpected label status: {status}"))

    inconsistent_labels = {
        identity: values
        for identity, values in physical_leaf_labels.items()
        if len(values) > 1
    }

    if duplicate_keys:
        print("Duplicate manifest keys:", len(duplicate_keys))
        for key in sorted(duplicate_keys)[:10]:
            print("  ", key)

    if invalid_rows:
        print("\nInvalid records:")
        for item in invalid_rows[:20]:
            print("  ", item)

    if inconsistent_labels:
        print("\nInconsistent labels for the same physical leaf:")
        for identity, values in list(inconsistent_labels.items())[:20]:
            print("  ", identity, values)

    if duplicate_keys or invalid_rows or inconsistent_labels:
        raise ValueError(
            "Manifest validation failed. Outputs were not written."
        )

    if not labeled:
        raise ValueError("No labelled records available for supervised learning.")

    write_csv(LABELED_PATH, labeled)

    if unlabeled:
        write_csv(UNLABELED_PATH, unlabeled)

    unique_labeled_leaves = {
        (row["pot"], row["side"], row["leaf"])
        for row in labeled
    }
    unique_unlabeled_leaves = {
        (row["pot"], row["side"], row["leaf"])
        for row in unlabeled
    }

    treatment_counts = Counter(row["treatment"] for row in labeled)
    confidence_counts = Counter(row["confidence_level"] for row in labeled)
    sensor_counts = Counter(row["sensor"] for row in labeled)
    date_counts = Counter(
        (row["sensor"], row["acquisition_date"])
        for row in labeled
    )

    print("=" * 75)
    print("SUPERVISED MANIFEST VALIDATION")
    print("=" * 75)
    print("Input manifest rows:", len(rows))
    print("Labelled sensor-level rows:", len(labeled))
    print("Unlabelled sensor-level rows:", len(unlabeled))
    print("Unique labelled physical leaves:", len(unique_labeled_leaves))
    print("Unique unlabelled physical leaves:", len(unique_unlabeled_leaves))
    print("Unique pot groups:", len({row["group_id"] for row in labeled}))
    print("Duplicate manifest keys:", len(duplicate_keys))
    print("Inconsistent physical-leaf labels:", len(inconsistent_labels))
    print("Invalid records:", len(invalid_rows))

    print("\nTreatment counts (sensor-level rows):")
    for name, count in sorted(treatment_counts.items()):
        print(f"{name}: {count}")

    print("\nConfidence counts (sensor-level rows):")
    for name, count in sorted(confidence_counts.items()):
        print(f"{name}: {count}")

    print("\nLabelled records by sensor:")
    for name, count in sorted(sensor_counts.items()):
        print(f"{name}: {count}")

    print("\nLabelled records by sensor and date:")
    for key, count in sorted(date_counts.items()):
        print(f"{key[0]} | {key[1]}: {count}")

    print("\nSaved labelled manifest:", LABELED_PATH)
    if unlabeled:
        print("Saved unlabelled records:", UNLABELED_PATH)
    else:
        print("No unlabelled records found.")

    print("\nVALIDATION STATUS: PASSED")


if __name__ == "__main__":
    main()
