
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    ROOT
    / "artifacts"
    / "vnir_contiguous_regions"
    / "contiguous_region_pot_predictions.csv"
)

OUTPUT_DIR = ROOT / "artifacts" / "vnir_contiguous_regions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# MODELS TO COMPARE
# ============================================================

FULL_MODEL = "FULL_VNIR"
COMPACT_MODEL = "VNIR_600_750"


# ============================================================
# LOAD PREDICTIONS
# ============================================================

print("=" * 70)
print("PAIRED POT-LEVEL ERROR ANALYSIS")
print("=" * 70)

if not INPUT_PATH.exists():
    raise FileNotFoundError(f"Prediction file not found: {INPUT_PATH}")

df = pd.read_csv(INPUT_PATH)

required = {
    "Pot",
    "True_Label",
    "Predicted_Label",
    "Score",
    "Fold",
    "Region",
}

missing = required - set(df.columns)

if missing:
    raise ValueError(f"Missing required columns: {sorted(missing)}")


# ============================================================
# EXTRACT BOTH MODELS
# ============================================================

full = df[df["Region"] == FULL_MODEL].copy()
compact = df[df["Region"] == COMPACT_MODEL].copy()

if full.empty or compact.empty:
    raise ValueError(
        "Could not find both requested models in the prediction file."
    )

# One prediction per pot for each model.
for name, model_df in [
    (FULL_MODEL, full),
    (COMPACT_MODEL, compact),
]:
    if model_df["Pot"].duplicated().any():
        raise ValueError(f"Duplicate pot predictions found for {name}.")

# Join by pot so comparisons are paired.
comparison = full[
    ["Pot", "True_Label", "Predicted_Label", "Score", "Fold"]
].merge(
    compact[
        ["Pot", "True_Label", "Predicted_Label", "Score", "Fold"]
    ],
    on="Pot",
    suffixes=("_Full", "_Compact"),
    how="inner",
    validate="one_to_one",
)

if len(comparison) != 36:
    print(
        f"Warning: expected 36 matched pots, found {len(comparison)}."
    )

if (
    comparison["True_Label_Full"]
    != comparison["True_Label_Compact"]
).any():
    raise ValueError("The two models have inconsistent true labels.")

if (
    comparison["Fold_Full"]
    != comparison["Fold_Compact"]
).any():
    raise ValueError("The two models have inconsistent fold assignments.")

comparison["Full_Correct"] = (
    comparison["Predicted_Label_Full"]
    == comparison["True_Label_Full"]
)

comparison["Compact_Correct"] = (
    comparison["Predicted_Label_Compact"]
    == comparison["True_Label_Compact"]
)


# ============================================================
# OVERALL MODEL ACCURACY
# ============================================================

print("\n1. OVERALL POT-LEVEL PERFORMANCE")

for name, column in [
    (FULL_MODEL, "Full_Correct"),
    (COMPACT_MODEL, "Compact_Correct"),
]:
    correct = int(comparison[column].sum())
    total = len(comparison)

    print(
        f"{name}: {correct}/{total} correct "
        f"({correct / total:.4f})"
    )


# ============================================================
# PAIRED ERROR GROUPS
# ============================================================

full_only_correct = comparison[
    comparison["Full_Correct"]
    & ~comparison["Compact_Correct"]
].copy()

compact_only_correct = comparison[
    ~comparison["Full_Correct"]
    & comparison["Compact_Correct"]
].copy()

both_correct = comparison[
    comparison["Full_Correct"]
    & comparison["Compact_Correct"]
].copy()

both_wrong = comparison[
    ~comparison["Full_Correct"]
    & ~comparison["Compact_Correct"]
].copy()

print("\n2. PAIRED ERROR GROUPS")

print(
    f"Both correct: {len(both_correct)} pots"
)

print(
    f"Both wrong: {len(both_wrong)} pots"
)

print(
    f"Full VNIR correct, compact wrong: "
    f"{len(full_only_correct)} pots"
)

print(
    f"Compact correct, full VNIR wrong: "
    f"{len(compact_only_correct)} pots"
)


# ============================================================
# DISPLAY INDIVIDUAL POTS
# ============================================================

def print_pots(title, data):
    print(f"\n{title}")

    if data.empty:
        print("None")
        return

    columns = [
        "Pot",
        "True_Label_Full",
        "Predicted_Label_Full",
        "Predicted_Label_Compact",
        "Score_Full",
        "Score_Compact",
    ]

    print(
        data[columns].sort_values("Pot").to_string(
            index=False
        )
    )


print_pots("3. BOTH MODELS CORRECT", both_correct)
print_pots("4. BOTH MODELS WRONG", both_wrong)

print_pots(
    "5. FULL VNIR CORRECT, COMPACT WRONG",
    full_only_correct,
)

print_pots(
    "6. COMPACT CORRECT, FULL VNIR WRONG",
    compact_only_correct,
)


# ============================================================
# PAIRED SIGNIFICANCE TEST
# ============================================================

# Exact two-sided McNemar test using the binomial distribution.
a = len(full_only_correct)
b = len(compact_only_correct)
discordant = a + b

print("\n7. PAIRED STATISTICAL COMPARISON")

print("Full-only correct:", a)
print("Compact-only correct:", b)
print("Discordant pots:", discordant)

if discordant == 0:
    p_value = 1.0
    print("No discordant predictions; p-value = 1.0")
else:
    result = binomtest(
        k=a,
        n=discordant,
        p=0.5,
        alternative="two-sided",
    )
    p_value = result.pvalue
    print(f"Exact two-sided p-value: {p_value:.6f}")

if p_value < 0.05:
    print("Difference is statistically significant at 0.05.")
else:
    print("No statistically significant difference at 0.05.")


# ============================================================
# CONFUSION MATRICES
# ============================================================

cm_full = confusion_matrix(
    comparison["True_Label_Full"],
    comparison["Predicted_Label_Full"],
    labels=[0, 1],
)

cm_compact = confusion_matrix(
    comparison["True_Label_Compact"],
    comparison["Predicted_Label_Compact"],
    labels=[0, 1],
)

print("\n8. CONFUSION MATRICES")

print("\nFull VNIR:")
print(cm_full)

print("\n600–750 nm:")
print(cm_compact)


# ============================================================
# SAVE COMPARISON OUTPUTS
# ============================================================

comparison["Error_Group"] = "Both correct"

comparison.loc[
    both_wrong.index, "Error_Group"
] = "Both wrong"

comparison.loc[
    full_only_correct.index, "Error_Group"
] = "Full VNIR only correct"

comparison.loc[
    compact_only_correct.index, "Error_Group"
] = "Compact only correct"

comparison.to_csv(
    OUTPUT_DIR / "paired_model_pot_comparison.csv",
    index=False,
)

summary = pd.DataFrame([
    {
        "Model": FULL_MODEL,
        "Correct_Pots": int(comparison["Full_Correct"].sum()),
        "Total_Pots": len(comparison),
    },
    {
        "Model": COMPACT_MODEL,
        "Correct_Pots": int(comparison["Compact_Correct"].sum()),
        "Total_Pots": len(comparison),
    },
])

summary.to_csv(
    OUTPUT_DIR / "paired_model_accuracy.csv",
    index=False,
)

groups = pd.DataFrame([
    {"Error_Group": "Both correct", "Number_of_Pots": len(both_correct)},
    {"Error_Group": "Both wrong", "Number_of_Pots": len(both_wrong)},
    {
        "Error_Group": "Full VNIR only correct",
        "Number_of_Pots": len(full_only_correct),
    },
    {
        "Error_Group": "Compact only correct",
        "Number_of_Pots": len(compact_only_correct),
    },
])

groups.to_csv(
    OUTPUT_DIR / "paired_error_groups.csv",
    index=False,
)

print("\n9. SAVED FILES")
print(OUTPUT_DIR / "paired_model_pot_comparison.csv")
print(OUTPUT_DIR / "paired_model_accuracy.csv")
print(OUTPUT_DIR / "paired_error_groups.csv")

print("\nPaired error analysis completed.")
