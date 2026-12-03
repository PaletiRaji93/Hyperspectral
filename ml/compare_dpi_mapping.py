

from pathlib import Path
import pandas as pd

ROOT = Path("dataset/raw")
META = Path("dataset/metadata/Data annotation")

DPIS = [-1, 0, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
DATES = ["20210316", "20210323"]

for sensor in ["VNIR", "SWIR"]:

    metadata_file = META / f"{sensor}_data.csv"

    df = pd.read_csv(
        metadata_file,
        sep=";",
        skiprows=3,
        encoding="cp1252",
        engine="python",
        dtype=str,
        keep_default_na=False
    )

    print("\n" + "=" * 75)
    print(f"SENSOR: {sensor}")
    print("=" * 75)

    for date in DATES:

        dated_path = ROOT / sensor / date

        # March 16 uses a date-specific folder.
        # March 23 uses the sensor root if no date folder exists.
        base = dated_path if dated_path.is_dir() else ROOT / sensor

        actual = {}

        for folder in base.iterdir():

            if not folder.is_dir():
                continue

            name = folder.name

            if (
                len(name) == 4
                and name[:2].isdigit()
                and name[2:] in ["_G", "_D"]
            ):
                actual[name] = len(
                    list(folder.glob("*_leaf*.csv"))
                )

        print(f"\nDATE: {date}")
        print(f"Annotation folders found: {len(actual)}")

        scores = []

        for j, dpi in enumerate(DPIS):

            mismatches = []
            compared = 0
            empty_metadata = 0
            technical_na = 0
            missing_folders = 0

            # Compare only folders that physically exist.
            for sample_id, observed in sorted(actual.items()):

                pot = sample_id[:2]
                side = sample_id[-1]

                matching = df[
                    df.iloc[:, 0].astype(str).str.strip().str.zfill(2)
                    == pot
                ]

                if matching.empty:
                    missing_folders += 1
                    continue

                row = matching.iloc[0]

                column = 3 + 2 * j if side == "G" else 4 + 2 * j
                value = str(row.iloc[column]).strip()

                # Empty means no acquisition due to sampling.
                if value == "":
                    empty_metadata += 1
                    continue

                # NA means technical malfunction.
                if value.upper() == "NA":
                    technical_na += 1
                    continue

                try:
                    expected = int(float(value))
                except ValueError:
                    print(
                        f"WARNING: Invalid metadata: "
                        f"{sample_id}, DPI {dpi}, value={value}"
                    )
                    continue

                compared += 1

                if observed != expected:
                    mismatches.append(
                        (sample_id, expected, observed)
                    )

            # Identify metadata records with no physical folder.
            metadata_without_folder = 0

            for _, row in df.iterrows():

                pot = str(row.iloc[0]).strip().zfill(2)

                for side, column in [
                    ("G", 3 + 2 * j),
                    ("D", 4 + 2 * j)
                ]:

                    value = str(row.iloc[column]).strip()

                    if value == "" or value.upper() == "NA":
                        continue

                    sample_id = f"{pot}_{side}"

                    if sample_id not in actual:
                        metadata_without_folder += 1

            scores.append({
                "dpi": dpi,
                "mismatches": len(mismatches),
                "compared": compared,
                "empty": empty_metadata,
                "na": technical_na,
                "missing": missing_folders,
                "metadata_without_folder": metadata_without_folder,
                "examples": mismatches[:8]
            })

        # Prioritize fewer mismatches, then more comparisons.
        scores.sort(
            key=lambda x: (
                x["mismatches"],
                -x["compared"]
            )
        )

        for result in scores:

            print(
                f"DPI {result['dpi']:>2}: "
                f"mismatches={result['mismatches']}, "
                f"compared={result['compared']}, "
                f"empty_metadata={result['empty']}, "
                f"technical_NA={result['na']}, "
                f"missing_metadata_rows={result['missing']}, "
                f"metadata_without_folder={result['metadata_without_folder']}, "
                f"examples={result['examples']}"
            )

        best = scores[0]

        print("\nBEST CANDIDATE:")
        print(f"  DPI: {best['dpi']}")
        print(f"  Mismatches: {best['mismatches']}")
        print(f"  Valid comparisons: {best['compared']}")
        print(f"  Empty metadata skipped: {best['empty']}")
        print(f"  Technical NA skipped: {best['na']}")

print("\nCorrected DPI comparison completed.")

