
from pathlib import Path
import csv

ROOT = Path("dataset/raw")
SAMPLE = "13_G"
LEAVES = ("leaf1", "leaf2")


def main():
    print("=" * 75)
    print("LEAF ANNOTATION CSV SCHEMA INSPECTION")
    print("=" * 75)

    for sensor in ("VNIR", "SWIR"):
        folder = ROOT / sensor / SAMPLE

        if not folder.is_dir():
            raise FileNotFoundError(f"Sample folder not found: {folder}")

        for leaf in LEAVES:
            path = folder / f"{SAMPLE}_{leaf}.csv"

            if not path.is_file():
                raise FileNotFoundError(f"Annotation file not found: {path}")

            print(f"\n{'-' * 75}")
            print(f"Sensor: {sensor} | File: {path.name}")
            print("File size:", path.stat().st_size, "bytes")

            text = path.read_text(
                encoding="utf-8-sig",
                errors="replace",
            )

            lines = text.splitlines()

            print("Total text lines:", len(lines))
            print("\nFirst 5 raw lines:")

            for line in lines[:5]:
                print(repr(line))

            try:
                dialect = csv.Sniffer().sniff(
                    text[:8192],
                    delimiters=",;\t",
                )
                delimiter = dialect.delimiter
            except csv.Error:
                delimiter = ","

            print("\nDetected delimiter:", repr(delimiter))

            with path.open(
                "r",
                encoding="utf-8-sig",
                errors="replace",
                newline="",
            ) as file:
                reader = csv.reader(file, delimiter=delimiter)
                parsed_rows = list(reader)

            print("Parsed rows:", len(parsed_rows))
            print(
                "Column counts in first 5 rows:",
                [len(row) for row in parsed_rows[:5]],
            )

            print("\nFirst 5 parsed rows:")
            for row in parsed_rows[:5]:
                print(row)

            if parsed_rows:
                print("First row:", parsed_rows[0])
                print("Second row:", parsed_rows[1] if len(parsed_rows) > 1 else "Not available")

    print("\nInspection completed. No source files were modified.")


if __name__ == "__main__":
    main()
