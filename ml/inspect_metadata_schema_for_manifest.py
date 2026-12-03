
from pathlib import Path
import pandas as pd

METADATA_DIR = Path("dataset/metadata/Data annotation")

FILES = [
    "Data_description.csv",
    "VNIR_data.csv",
    "SWIR_data.csv",
]

print("=" * 80)
print("OFFICIAL METADATA SCHEMA INSPECTION")
print("=" * 80)

for filename in FILES:
    path = METADATA_DIR / filename

    print("\n" + "=" * 80)
    print("FILE:", filename)
    print("PATH:", path)
    print("=" * 80)

    if not path.is_file():
        print("ERROR: File not found.")
        continue

    try:
        # Read the original table without changing the source file.
        df = pd.read_csv(
            path,
            sep=";",
            skiprows=3,
            encoding="cp1252",
            engine="python",
            dtype=str,
            keep_default_na=False
        )

        print("Rows:", len(df))
        print("Columns:", len(df.columns))

        print("\nCOLUMN NAMES:")
        for index, column in enumerate(df.columns):
            print(f"{index:03d}: {column!r}")

        print("\nFIRST FIVE DATA ROWS:")
        print(df.head(5).to_string(index=False))

        print("\nEMPTY VALUE COUNTS:")
        for column in df.columns:
            empty_count = (
                df[column].astype(str).str.strip() == ""
            ).sum()

            if empty_count:
                print(f"{column}: {empty_count}")

    except Exception as exc:
        print("ERROR while reading file:")
        print(type(exc).__name__, str(exc))

print("\n" + "=" * 80)
print("METADATA INSPECTION COMPLETED")
print("=" * 80)
