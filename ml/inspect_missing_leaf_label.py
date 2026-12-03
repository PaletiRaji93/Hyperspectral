
from pathlib import Path
import csv

LABEL_PATH = Path("dataset/metadata/Data annotation/Data_description.csv")
INVENTORY_PATH = Path("artifacts/acquisition_inventory.csv")

TARGET_POT = 20
TARGET_SIDE = "D"
TARGET_LEAF = 3


def clean(value):
    return (value or "").strip().replace("\ufeff", "")


def main():
    if not LABEL_PATH.is_file():
        raise FileNotFoundError(LABEL_PATH)

    if not INVENTORY_PATH.is_file():
        raise FileNotFoundError(INVENTORY_PATH)

    with LABEL_PATH.open("r", encoding="cp1252", newline="") as file:
        rows = list(csv.reader(file, delimiter=";"))

    headers = [clean(value) for value in rows[2]]
    required = [
        "Pot [1]", "Side [2]", "Leaf [3]",
        "Genotype [4]", "Treatment [5]", "Confidence level [6]",
    ]

    missing = [name for name in required if name not in headers]
    if missing:
        raise ValueError(f"Required columns not found: {missing}")

    indexes = {name: headers.index(name) for name in required}

    print("=" * 75)
    print("OFFICIAL LABEL RECORDS: POT 20, SIDE D")
    print("=" * 75)

    matching_labels = []

    for line_number, row in enumerate(rows[3:], start=4):
        values = {
            name: clean(row[index]) if index < len(row) else ""
            for name, index in indexes.items()
        }

        if values["Pot [1]"] == str(TARGET_POT) and values["Side [2]"].upper() == TARGET_SIDE:
            matching_labels.append(values)
            print(
                f"CSV row {line_number}: "
                f"leaf={values['Leaf [3]']}, "
                f"genotype={values['Genotype [4]']}, "
                f"treatment={values['Treatment [5]']}, "
                f"confidence={values['Confidence level [6]']}"
            )

    print("\nOfficial label records for 20_D:", len(matching_labels))
    print(
        "Is leaf 3 officially labelled:",
        any(item["Leaf [3]"] == str(TARGET_LEAF) for item in matching_labels),
    )

    with INVENTORY_PATH.open("r", encoding="utf-8-sig", newline="") as file:
        inventory = list(csv.DictReader(file))

    print("\n" + "=" * 75)
    print("ACQUISITION AND ANNOTATION FILES FOR 20_D")
    print("=" * 75)

    found = 0

    for record in inventory:
        if clean(record["sample_id"]) != "20_D":
            continue

        folder = Path(record["sample_folder"])
        annotation_files = sorted(folder.glob("*leaf*.csv"))

        print(f"\nSensor: {record['sensor']}")
        print(f"Date: {record['acquisition_date']}")
        print(f"Folder: {folder}")
        print("Annotation files:", [path.name for path in annotation_files])

        target_files = [
            path for path in annotation_files
            if path.stem.lower().endswith(f"leaf{TARGET_LEAF}")
            or path.stem.lower() == f"leaf{TARGET_LEAF}"
        ]

        print("Leaf 3 annotation file found:", bool(target_files))
        found += len(target_files)

    print("\nTotal leaf 3 annotation files found:", found)
    print("\nInspection completed. No source files were modified.")


if __name__ == "__main__":
    main()
