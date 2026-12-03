
from pathlib import Path
import re
import csv
from collections import Counter

ROOT = Path("dataset/raw")
OUTPUT = Path("artifacts/envi_header_audit.csv")

SCALAR_FIELDS = [
    "samples",
    "lines",
    "bands",
    "data_type",
    "interleave",
    "header_offset",
    "data_ignore_value",
    "wavelength_units",
]


def get_scalar(text, field):
    pattern = rf"^\s*{re.escape(field)}\s*=\s*([^\r\n]+)"
    match = re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE)

    if not match:
        return ""

    return match.group(1).strip().strip('"').strip("'")


def get_wavelength_count(text):
    match = re.search(
        r"wavelength\s*=\s*\{(.*?)\}",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    if not match:
        return 0

    values = re.findall(
        r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?",
        match.group(1),
    )
    return len(values)


def main():
    if not ROOT.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {ROOT}")

    records = []
    errors = []
    signatures = Counter()

    print("=" * 75)
    print("ENVI HEADER METADATA AUDIT")
    print("=" * 75)

    for sensor in ("VNIR", "SWIR"):
        sensor_root = ROOT / sensor

        if not sensor_root.is_dir():
            raise FileNotFoundError(f"Sensor directory not found: {sensor_root}")

        headers = sorted(sensor_root.rglob("*.hdr"))
        print(f"\n{sensor}: {len(headers)} headers")

        for header in headers:
            try:
                text = header.read_text(
                    encoding="latin1",
                    errors="replace",
                )

                record = {
                    "sensor": sensor,
                    "sample_id": header.parent.name,
                    "header_path": str(header),
                }

                for field in SCALAR_FIELDS:
                    record[field] = get_scalar(text, field)

                record["wavelength_count"] = get_wavelength_count(text)

                required = ("samples", "lines", "bands", "interleave")
                missing = [
                    field for field in required
                    if not record[field]
                ]

                if missing:
                    errors.append(
                        (str(header), f"Missing fields: {missing}")
                    )

                try:
                    samples = int(record["samples"])
                    lines = int(record["lines"])
                    bands = int(record["bands"])
                    wavelength_count = record["wavelength_count"]

                    if min(samples, lines, bands) <= 0:
                        errors.append(
                            (str(header), "Non-positive cube dimension")
                        )

                    if wavelength_count and wavelength_count != bands:
                        errors.append((
                            str(header),
                            f"Wavelength count {wavelength_count} "
                            f"does not equal bands {bands}",
                        ))

                    signature = (
                        sensor,
                        samples,
                        lines,
                        bands,
                        record["interleave"].lower(),
                    )
                    signatures[signature] += 1

                except (ValueError, TypeError):
                    errors.append(
                        (str(header), "Invalid numeric dimension metadata")
                    )

                records.append(record)

            except OSError as exc:
                errors.append((str(header), f"Could not read header: {exc}"))

    if not records:
        raise ValueError("No ENVI headers could be inspected.")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "sensor",
        "sample_id",
        "header_path",
        *SCALAR_FIELDS,
        "wavelength_count",
    ]

    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print("\n" + "=" * 75)
    print("CUBE FORMAT GROUPS")
    print("=" * 75)

    for signature, count in sorted(signatures.items()):
        sensor, samples, lines, bands, interleave = signature
        print(
            f"{sensor}: samples={samples}, lines={lines}, "
            f"bands={bands}, interleave={interleave}, files={count}"
        )

    print("\n" + "=" * 75)
    print("HEADER AUDIT SUMMARY")
    print("=" * 75)
    print("Headers inspected:", len(records))
    print("Header errors or inconsistencies:", len(errors))

    sensor_counts = Counter(row["sensor"] for row in records)
    print("\nHeaders by sensor:")
    for sensor, count in sorted(sensor_counts.items()):
        print(f"{sensor}: {count}")

    if errors:
        print("\nFirst 25 issues:")
        for path, reason in errors[:25]:
            print(f"{path}: {reason}")

    print("\nAudit saved to:", OUTPUT)
    print("Original headers and hyperspectral cubes were not modified.")

    if errors:
        print("\nAUDIT STATUS: REVIEW REQUIRED")
    else:
        print("\nAUDIT STATUS: NO HEADER ERRORS DETECTED")


if __name__ == "__main__":
    main()
