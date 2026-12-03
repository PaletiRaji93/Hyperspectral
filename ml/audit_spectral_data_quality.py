
from pathlib import Path
import csv
import re
import numpy as np
from spectral import open_image

INVENTORY_PATH = Path("artifacts/acquisition_inventory.csv")
OUTPUT_PATH = Path("artifacts/spectral_quality_audit.csv")
CHUNK_SIZE = 1024

SENSORS = ("VNIR", "SWIR")


def get_header_value(text, field):
    match = re.search(
        rf"^\s*{re.escape(field)}\s*=\s*([^\r\n]+)",
        text,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    return match.group(1).strip().strip('"').strip("'") if match else ""


def read_coordinates(path):
    coordinates = np.loadtxt(
        path,
        delimiter=",",
        dtype=np.int64,
        ndmin=2,
    )

    if coordinates.shape[1] != 2:
        raise ValueError(f"Expected two coordinate columns: {path}")

    if np.any(coordinates < 1):
        raise ValueError(f"Non-positive coordinate found: {path}")

    return coordinates


def inspect_leaf(cube, coordinates, ignore_value):
    total_pixels = len(coordinates)
    bands = cube.shape[2]

    nonfinite_pixels = 0
    ignore_pixels = 0
    zero_pixels = 0
    saturation_pixels = 0

    nonfinite_values = 0
    ignore_values = 0
    zero_values = 0
    saturation_values = 0

    valid_pixels = 0
    minimum = float("inf")
    maximum = float("-inf")

    for start in range(0, total_pixels, CHUNK_SIZE):
        chunk = coordinates[start:start + CHUNK_SIZE]

        rows = chunk[:, 0] - 1
        cols = chunk[:, 1] - 1

        spectra = np.asarray(cube[rows, cols, :])

        finite = np.isfinite(spectra)
        has_nonfinite = ~finite

        if ignore_value != "":
            ignore_mask = spectra == float(ignore_value)
        else:
            ignore_mask = np.zeros(spectra.shape, dtype=bool)

        zero_mask = spectra == 0
        saturation_mask = spectra == 65535

        nonfinite_values += int(np.count_nonzero(has_nonfinite))
        ignore_values += int(np.count_nonzero(ignore_mask))
        zero_values += int(np.count_nonzero(zero_mask))
        saturation_values += int(np.count_nonzero(saturation_mask))

        nonfinite_pixels += int(np.count_nonzero(np.any(has_nonfinite, axis=1)))
        ignore_pixels += int(np.count_nonzero(np.any(ignore_mask, axis=1)))
        zero_pixels += int(np.count_nonzero(np.any(zero_mask, axis=1)))
        saturation_pixels += int(
            np.count_nonzero(np.any(saturation_mask, axis=1))
        )

        usable = finite & ~ignore_mask
        valid_pixels += int(np.count_nonzero(np.all(usable, axis=1)))

        finite_values = spectra[finite]

        if finite_values.size:
            minimum = min(minimum, float(np.min(finite_values)))
            maximum = max(maximum, float(np.max(finite_values)))

    return {
        "annotated_pixels": total_pixels,
        "bands": bands,
        "nonfinite_pixels": nonfinite_pixels,
        "ignore_pixels": ignore_pixels,
        "zero_pixels": zero_pixels,
        "saturation_65535_pixels": saturation_pixels,
        "nonfinite_values": nonfinite_values,
        "ignore_values": ignore_values,
        "zero_values": zero_values,
        "saturation_65535_values": saturation_values,
        "all_band_finite_nonignore_pixels": valid_pixels,
        "minimum_finite_value": minimum if minimum != float("inf") else "",
        "maximum_finite_value": maximum if maximum != float("-inf") else "",
    }


def main():
    if not INVENTORY_PATH.is_file():
        raise FileNotFoundError(INVENTORY_PATH)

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

    print("=" * 75)
    print("SPECTRAL DATA QUALITY AUDIT")
    print("=" * 75)
    print("Acquisitions to inspect:", len(inventory))
    print("Chunk size:", CHUNK_SIZE, "annotated pixels")

    for index, record in enumerate(inventory, start=1):
        sensor = record["sensor"].strip()
        sample_id = record["sample_id"].strip()
        date = record["acquisition_date"].strip()
        folder = Path(record["sample_folder"])
        header_path = Path(record["header_path"])

        try:
            if not header_path.is_file():
                raise FileNotFoundError(header_path)

            header_text = header_path.read_text(
                encoding="latin1",
                errors="replace",
            )

            ignore_value = get_header_value(
                header_text,
                "data ignore value",
            )

            image = open_image(str(header_path))
            cube = image.open_memmap(writable=False)

            if cube.ndim != 3:
                raise ValueError(f"Expected 3D cube, received {cube.shape}")

            expected_lines = int(get_header_value(header_text, "lines"))
            expected_samples = int(get_header_value(header_text, "samples"))

            if cube.shape[:2] != (expected_lines, expected_samples):
                raise ValueError(
                    f"Cube shape {cube.shape[:2]} does not match "
                    f"header dimensions {(expected_lines, expected_samples)}"
                )

            leaf_ids = [
                item.strip()
                for item in record["leaf_ids"].split(",")
                if item.strip()
            ]

            for leaf_name in leaf_ids:
                annotation_path = folder / f"{sample_id}_{leaf_name}.csv"

                if not annotation_path.is_file():
                    raise FileNotFoundError(annotation_path)

                coordinates = read_coordinates(annotation_path)

                if (
                    np.any(coordinates[:, 0] > cube.shape[0])
                    or np.any(coordinates[:, 1] > cube.shape[1])
                ):
                    raise ValueError(
                        f"Out-of-bounds coordinates: {annotation_path}"
                    )

                metrics = inspect_leaf(
                    cube,
                    coordinates,
                    ignore_value,
                )

                results.append({
                    "sensor": sensor,
                    "acquisition_date": date,
                    "sample_id": sample_id,
                    "leaf_id": leaf_name,
                    "ignore_value": ignore_value,
                    "cube_lines": cube.shape[0],
                    "cube_samples": cube.shape[1],
                    "header_path": str(header_path),
                    "annotation_path": str(annotation_path),
                    **metrics,
                })

            del cube
            del image

        except Exception as exc:
            errors.append({
                "sensor": sensor,
                "date": date,
                "sample_id": sample_id,
                "error": str(exc),
            })

        if index % 20 == 0 or index == len(inventory):
            print(f"Processed {index}/{len(inventory)} acquisitions")

    if results:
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

    print("\n" + "=" * 75)
    print("SPECTRAL QUALITY SUMMARY")
    print("=" * 75)
    print("Annotation files successfully inspected:", len(results))
    print("Acquisition-level errors:", len(errors))

    for sensor in SENSORS:
        sensor_rows = [
            row for row in results if row["sensor"] == sensor
        ]

        print(f"\n{sensor}")
        print("Annotation files:", len(sensor_rows))
        print(
            "Annotated pixels:",
            sum(row["annotated_pixels"] for row in sensor_rows),
        )
        print(
            "Pixels containing non-finite values:",
            sum(row["nonfinite_pixels"] for row in sensor_rows),
        )
        print(
            "Pixels containing header ignore values:",
            sum(row["ignore_pixels"] for row in sensor_rows),
        )
        print(
            "Pixels containing zero values:",
            sum(row["zero_pixels"] for row in sensor_rows),
        )
        print(
            "Pixels containing 65535:",
            sum(row["saturation_65535_pixels"] for row in sensor_rows),
        )

        finite_values = [
            row for row in sensor_rows
            if row["minimum_finite_value"] != ""
        ]

        if finite_values:
            print(
                "Minimum finite value:",
                min(row["minimum_finite_value"] for row in finite_values),
            )
            print(
                "Maximum finite value:",
                max(row["maximum_finite_value"] for row in finite_values),
            )

    if errors:
        print("\nFirst 20 acquisition errors:")
        for error in errors[:20]:
            print(error)

    print("\nDetailed report:", OUTPUT_PATH)
    print("Original data files were not modified.")

    if errors:
        print("\nAUDIT STATUS: REVIEW REQUIRED")
    elif len(results) != sum(
        int(record["annotation_count"]) for record in inventory
    ):
        print("\nAUDIT STATUS: REVIEW REQUIRED — annotation count mismatch")
    else:
        print("\nAUDIT STATUS: ALL ANNOTATION SPECTRA INSPECTED")


if __name__ == "__main__":
    main()
