
from pathlib import Path
import csv
import pandas as pd

BASE = Path("dataset/metadata/Data annotation")

FILES = [
    "Data_description.csv",
    "VNIR_data.csv",
    "SWIR_data.csv",
]

print("=" * 90)
print("RAW OFFICIAL METADATA LAYOUT AUDIT")
print("=" * 90)


def read_raw_rows(path):
    with open(path, "r", encoding="cp1252", newline="") as f:
        return list(csv.reader(f, delimiter=";"))


for filename in FILES:
    path = BASE / filename

    print("\n" + "#" * 90)
    print("FILE:", filename)
    print("#" * 90)

    if not path.is_file():
        print("ERROR: File not found:", path)
        continue

    rows = read_raw_rows(path)

    print("Total raw rows:", len(rows))

    print("\nFIRST 8 RAW ROWS:")
    for i, row in enumerate(rows[:8]):
        print(f"RAW ROW {i}: {row}")

    print("\nLAST 10 RAW ROWS:")
    start = max(0, len(rows) - 10)

    for i in range(start, len(rows)):
        print(f"RAW ROW {i}: {rows[i]}")

    if filename in ("VNIR_data.csv", "SWIR_data.csv"):
        print("\nPOT ROW VALIDATION:")

        valid_pots = []
        empty_first_column = []

        for i, row in enumerate(rows):
            first = row[0].strip() if row else ""

            if first.isdigit():
                valid_pots.append((i, first))
            elif not first:
                empty_first_column.append(i)

        print("Rows with numeric pot identifiers:", len(valid_pots))
        print("Pot IDs:", [pot for _, pot in valid_pots])
        print("Rows with empty first column:", empty_first_column)

    if filename == "Data_description.csv":
        print("\nDATA_DESCRIPTION HEADER TEST:")

        for skip in (2, 3):
            print(f"\nTesting skiprows={skip}")

            df = pd.read_csv(
                path,
                sep=";",
                skiprows=skip,
                encoding="cp1252",
                engine="python",
                dtype=str,
                keep_default_na=False
            )

            print("Columns:", list(df.columns))
            print("Rows:", len(df))
            print("First 5 records:")
            print(df.head(5).to_string(index=False))

            print("Non-empty first-column records:", 
                  (df.iloc[:, 0].astype(str).str.strip() != "").sum())

print("\n" + "=" * 90)
print("RAW METADATA LAYOUT AUDIT COMPLETED")
print("=" * 90)
