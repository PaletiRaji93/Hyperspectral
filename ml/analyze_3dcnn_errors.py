
import pandas as pd
from pathlib import Path

BASE = Path("outputs/3dcnn")
CV_DIR = BASE / "group_cv"

# Load out-of-fold predictions
pot_predictions = pd.read_csv(
    CV_DIR / "oof_pot_predictions.csv"
)

leaf_predictions = pd.read_csv(
    CV_DIR / "oof_leaf_predictions.csv"
)

patch_metadata = pd.read_csv(
    BASE / "vnir_patch_index.csv"
)

# Ensure consistent pot identifiers
pot_predictions["Pot"] = pot_predictions["Pot"].astype(str)
leaf_predictions["Pot"] = leaf_predictions["Pot"].astype(str)
patch_metadata["Pot"] = patch_metadata["Pot"].astype(str)

# --------------------------------------------------
# 1. Get metadata for each pot
# --------------------------------------------------

pot_metadata = (
    patch_metadata.groupby("Pot")
    .agg(
        Genotype=("Genotype", "first"),
        Treatment=("Treatment", "first"),
        Disease_Label=("Disease_Label", "first"),
        Samples=("Sample_ID", "nunique"),
        Leaves=("Leaf", "nunique"),
        Patches=("Patch_ID", "count")
    )
    .reset_index()
)

# Merge metadata with predictions
pot_analysis = pot_predictions.merge(
    pot_metadata,
    on="Pot",
    how="left"
)

pot_analysis["Correct"] = (
    pot_analysis["y_true"] == pot_analysis["y_pred"]
)

print("\n" + "=" * 75)
print("POT-LEVEL ERROR ANALYSIS")
print("=" * 75)

print(
    pot_analysis[
        [
            "Pot",
            "Genotype",
            "Treatment",
            "y_true",
            "infected_probability",
            "y_pred",
            "Correct"
        ]
    ].to_string(index=False)
)

# --------------------------------------------------
# 2. Performance by genotype
# --------------------------------------------------

print("\n" + "=" * 75)
print("PERFORMANCE BY GENOTYPE")
print("=" * 75)

genotype_results = (
    pot_analysis.groupby("Genotype")
    .agg(
        Pots=("Pot", "count"),
        Correct=("Correct", "sum"),
        Accuracy=("Correct", "mean"),
        Mean_Infected_Probability=(
            "infected_probability", "mean"
        )
    )
    .reset_index()
)

genotype_results["Accuracy"] *= 100

print(genotype_results.to_string(index=False))

# --------------------------------------------------
# 3. Performance by treatment
# --------------------------------------------------

print("\n" + "=" * 75)
print("PERFORMANCE BY TREATMENT")
print("=" * 75)

treatment_results = (
    pot_analysis.groupby("Treatment")
    .agg(
        Pots=("Pot", "count"),
        Accuracy=("Correct", "mean"),
        Mean_Infected_Probability=(
            "infected_probability", "mean"
        )
    )
    .reset_index()
)

treatment_results["Accuracy"] *= 100

print(treatment_results.to_string(index=False))

# --------------------------------------------------
# 4. Leaf-level prediction analysis by pot
# --------------------------------------------------

leaf_results = (
    leaf_predictions.groupby("Pot")
    .agg(
        Total_Leaves=("Leaf", "count"),
        Correct_Leaves=(
            "y_true",
            lambda x: 0
        )
    )
    .reset_index()
)

leaf_predictions["Correct"] = (
    leaf_predictions["y_true"]
    == leaf_predictions["y_pred"]
)

leaf_results = (
    leaf_predictions.groupby("Pot")
    .agg(
        Total_Leaves=("Leaf", "count"),
        Correct_Leaves=("Correct", "sum")
    )
    .reset_index()
)

leaf_results["Leaf_Accuracy"] = (
    leaf_results["Correct_Leaves"]
    / leaf_results["Total_Leaves"] * 100
)

print("\n" + "=" * 75)
print("LEAF ACCURACY BY POT")
print("=" * 75)

print(leaf_results.to_string(index=False))

# --------------------------------------------------
# 5. Save analysis results
# --------------------------------------------------

pot_analysis.to_csv(
    CV_DIR / "pot_error_analysis.csv",
    index=False
)

genotype_results.to_csv(
    CV_DIR / "genotype_error_analysis.csv",
    index=False
)

leaf_results.to_csv(
    CV_DIR / "leaf_error_analysis.csv",
    index=False
)

print("\nAnalysis files saved in:")
print(CV_DIR)

print("\nAnalysis completed successfully.")
