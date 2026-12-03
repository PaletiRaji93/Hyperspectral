

import csv
from pathlib import Path

metadata_dir = Path("dataset/metadata/Data annotation")

for sensor in ["VNIR", "SWIR"]:
    file = metadata_dir / f"{sensor}_data.csv"

    print("\n" + "=" * 65)
    print(f"{sensor} - POT 20 DPI MAPPING")
    print("=" * 65)

    if not file.is_file():
        print("ERROR: File not found:", file)
        continue

    with file.open(
        "r",
        encoding="cp1252",
        newline=""
    ) as f:
        rows = list(csv.reader(f, delimiter=";"))

    dpi_row_index = next(
        (
            i for i, row in enumerate(rows)
            if any("Date (dpi)" in cell for cell in row)
        ),
        None
    )

    if dpi_row_index is None:
        print("ERROR: DPI header not found.")
        continue

    dpi_row = rows[dpi_row_index]
    leaf_header = rows[dpi_row_index + 1]

    pot_row = next(
        (
            row for row in rows[dpi_row_index + 2:]
            if row and row[0].strip() == "20"
        ),
        None
    )

    if pot_row is None:
        print("ERROR: Pot 20 not found.")
        continue

    print("Pot:", pot_row[0])
    print("Genotype:", pot_row[1])
    print("Treatment:", pot_row[2])
    print("\nDPI-wise leaf counts:")

    for i in range(3, min(len(dpi_row), len(pot_row)), 2):
        dpi = dpi_row[i].strip()

        if not dpi:
            continue

        g_value = pot_row[i].strip()
        d_value = pot_row[i + 1].strip() if i + 1 < len(pot_row) else ""

        print(
            f"DPI {dpi:>3}: "
            f"G={g_value or 'EMPTY'}, "
            f"D={d_value or 'EMPTY'}"
        )

print("\nInspection completed.")
