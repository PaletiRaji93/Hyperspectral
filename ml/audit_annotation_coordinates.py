
from pathlib import Path
import csv
import re
from collections import Counter

INVENTORY_PATH = Path("artifacts/acquisition_inventory.csv")
OUTPUT_PATH = Path("artifacts/annotation_coordinate_audit.csv")


def read_header_dimensions(header_path):
    text = Path(header_path).read_text(
        encoding="latin1",
        errors="replace",
    )

    def get_integer(field):
        match = re.search(
            rf"^\s*{field}\s*=\s*(\d+)",
            text,
            flags=re.IGNORECASE | re.MULTILINE,
        )
        if not match:
            raise ValueError(f"Missing {field} in {header_path}")
        return int(match.group(1))

    return get_integer("lines"), get_integer("samples")


def parse_leaf_ids(value):
    result = []

    for item in (value or "").split(","):
        item = item.strip()
        if not item:
            continue

        match = re.fullmatch(r"leaf(\d+)", item, flags=re.IGNORECASE)
        if not match:
            raise ValueError(f"Unexpected leaf ID: {item}")

        result.append(int(match.group(1)))

    if len(result) != len(set(result)):
        raise ValueError(f"Duplicate leaf IDs in inventory: {value}")

    return sorted(result)


def audit_annotation(path, max_row, max_col):
    valid_count = 0
    malformed_count = 0
    out_of_bounds_count = 0
    duplicate_count = 0
    coordinates = set()
    row_values = []
    col_values = []

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file, delimiter=",")

        for line_number, values in enumerate(reader, start=1):
            if len(values) != 2:
                malformed_count += 1
                continue

            try:
                row = int(values[0].strip())
                col = int(values[1].strip())
            except ValueError:
                malformed_count += 1
                continue

            coordinate = (row, col)

            if coordinate in coordinates:
                duplicate_count += 1
            else:
                coordinates.add(coordinate)

            if not (1 <= row <= max_row and 1 <= col <= max_col):
                out_of_bounds_count += 1
                continue

            valid_count += 1
            row_values.append(row)
            col_values.append(col)

    return {
        "coordinate_count": valid_count,
        "malformed_rows": malformed_count,
        "out_of_bounds_rows": out_of_bounds_count,
        "duplicate_coordinates": duplicate_count,
        "min_row": min(row_values) if row_values else "",
        "max_row": max(row_values) if row_values else "",
        "min_col": min(col_values) if col_values else "",
        "max_col": max(col_values) if col_values else "",
    }


def main():
    if not INVENTORY_PATH.is_file():
        raise FileNotFoundError(
            f"Run the acquisition inventory first: {INVENTORY_PATH}"
        )

    with INVENTORY_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        inventory = list(csv.DictReader(file))

    if not inventory:
        raise ValueError("Acquisition inventory is empty.")

    results = []
    errors = []
    sensor_counts = Counter()
    date_counts = Counter()

    print("=" * 75)
    print("LEAF ANNOTATION COORDINATE AUDIT")
    print("=" * 75)

    for record in inventory:
        sensor = record["sensor"].strip()
        sample_id = record["sample_id"].strip()
        date = record["acquisition_date"].strip()
        folder = Path(record["sample_folder"])
        header_path = Path(record["header_path"])

        if not header_path.is_file():
            raise FileNotFoundError(f"Header not found: {header_path}")

        max_row, max_col = read_header_dimensions(header_path)
        leaf_ids = parse_leaf_ids(record["leaf_ids"])

        expected_count = int(record["annotation_count"])
        if expected_count != len(leaf_ids):
            errors.append(
                f"{sensor} {date} {sample_id}: inventory annotation count "
                f"({expected_count}) differs from leaf ID count ({len(leaf_ids)})"
            )

        for leaf_id in leaf_ids:
            annotation_path = folder / f"{sample_id}_leaf{leaf_id}.csv"

            if not annotation_path.is_file():
                errors.append(f"Missing annotation file: {annotation_path}")
                continue

            try:
                audit = audit_annotation(
                    annotation_path,
                    max_row,
                    max_col,
                )
            except OSError as exc:
                errors.append(f"Could not read {annotation_path}: {exc}")
                continue

            status = (
                "PASS"
                if (
                    audit["coordinate_count"] > 0
                    and audit["malformed_rows"] == 0
                    and audit["out_of_bounds_rows"] == 0
                    and audit["duplicate_coordinates"] == 0
                )
                else "REVIEW"
            )

            result = {
                "sensor": sensor,
                "acquisition_date": date,
                "sample_id": sample_id,
                "leaf_id": leaf_id,
                "image_lines": max_row,
                "image_samples": max_col,
                "annotation_path": str(annotation_path),
                **audit,
                "status": status,
            }

            results.append(result)
            sensor_counts[(sensor, status)] += 1
            date_counts[(sensor, date, status)] += 1

            if status != "PASS":
                errors.append(
                    f"{sensor} {date} {sample_id} leaf{leaf_id}: "
                    f"{audit}"
                )

    if not results:
        raise ValueError("No annotation files were successfully audited.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )
        writer.writeheader()
        writer.writerows(results)

    print("Acquisition records inspected:", len(inventory))
    print("Annotation files inspected:", len(results))
    print("Total annotated pixels:", sum(
        row["coordinate_count"] for row in results
    ))

    print("\nResults by sensor:")
    for sensor in ("VNIR", "SWIR"):
        passed = sensor_counts[(sensor, "PASS")]
        review = sensor_counts[(sensor, "REVIEW")]
        print(f"{sensor}: PASS={passed}, REVIEW={review}")

    print("\nResults by date:")
    for key in sorted(date_counts):
        sensor, date, status = key
        print(f"{sensor} | {date} | {status}: {date_counts[key]}")

    print("\nAnnotation issues:", len(errors))
    if errors:
        print("\nFirst 20 issues:")
        for error in errors[:20]:
            print(error)

    print("\nAudit saved to:", OUTPUT_PATH)
    print("Original annotations, headers, and cubes were not modified.")

    if errors:
        print("\nAUDIT STATUS: REVIEW REQUIRED")
    else:
        print("\nAUDIT STATUS: ALL ANNOTATION COORDINATES PASSED")


if __name__ == "__main__":
    main()
