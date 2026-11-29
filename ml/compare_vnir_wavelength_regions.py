
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "outputs/ml_datasets/multisensor_leaf_ml_dataset.csv"
)

FOLD_PATH = (
    ROOT / "outputs/3dcnn/group_cv/oof_patch_predictions.csv"
)

OUTPUT_DIR = ROOT / "artifacts/vnir_wavelength_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

GROUP = "Pot"
LABEL = "Disease_Label"

# ============================================================
# LOAD DATA
# ============================================================

print("=" * 72)
print("VNIR WAVELENGTH REGION COMPARISON")
print("=" * 72)

df = pd.read_csv(DATA_PATH)
fold_df = pd.read_csv(FOLD_PATH)

# Extract VNIR feature columns
vnir_cols = [
    c for c in df.columns
    if c.startswith("VNIR_mean_")
]

if len(vnir_cols) != 216:
    raise ValueError(
        f"Expected 216 VNIR features, found {len(vnir_cols)}"
    )

# Extract wavelength values from column names
def extract_wavelength(col):
    value = col.replace("VNIR_mean_", "")
    value = value.replace("nm", "")
    return float(value)

wavelengths = np.array([
    extract_wavelength(c) for c in vnir_cols
])

# Sort columns by actual wavelength
order = np.argsort(wavelengths)
wavelengths = wavelengths[order]
vnir_cols = [vnir_cols[i] for i in order]

print(f"\nTotal VNIR bands: {len(vnir_cols)}")
print(
    f"Wavelength range: "
    f"{wavelengths.min():.2f}–{wavelengths.max():.2f} nm"
)

# ============================================================
# RECOVER COMMON FOLD ASSIGNMENTS
# ============================================================

fold_col = next(
    (c for c in fold_df.columns if c.lower() == "fold"),
    None,
)

if fold_col is None:
    raise ValueError("Fold column not found.")

pot_folds = (
    fold_df[[GROUP, fold_col]]
    .drop_duplicates()
    .rename(columns={fold_col: "Fold"})
)

if pot_folds[GROUP].duplicated().any():
    raise ValueError("Multiple fold assignments found for a pot.")

df = df.merge(
    pot_folds,
    on=GROUP,
    how="left",
    validate="many_to_one",
)

if df["Fold"].isna().any():
    raise ValueError("Some pots do not have fold assignments.")

# ============================================================
# DEFINE WAVELENGTH REGIONS
# ============================================================

regions = {
    "FULL_VNIR_216": (411.0, 994.0),
    "VISIBLE_400_700": (400.0, 700.0),
    "RED_EDGE_680_750": (680.0, 750.0),
    "NIR_750_993": (750.0, 993.0),
    "INFORMATIVE_625_650": (625.0, 650.0),
}

region_columns = {}

print("\nSelected wavelength regions:")

for name, (low, high) in regions.items():

    selected = [
        col for col, wavelength in zip(vnir_cols, wavelengths)
        if low <= wavelength <= high
    ]

    if not selected:
        raise ValueError(f"No bands found for {name}")

    region_columns[name] = selected

    selected_wavelengths = [
        extract_wavelength(c) for c in selected
    ]

    print(
        f"{name}: {len(selected)} bands | "
        f"{min(selected_wavelengths):.2f}–"
        f"{max(selected_wavelengths):.2f} nm"
    )

# ============================================================
# VALIDATE FEATURES
# ============================================================

for name, cols in region_columns.items():

    values = df[cols].to_numpy(dtype=np.float64)

    if not np.isfinite(values).all():
        raise ValueError(
            f"Non-finite feature values in {name}"
        )

# ============================================================
# MODEL
# ============================================================

def create_model():

    return Pipeline([
        ("scaler", StandardScaler()),
        (
            "svm",
            SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                class_weight="balanced",
            ),
        ),
    ])


# ============================================================
# TRAIN AND EVALUATE
# ============================================================

fold_results = []
all_predictions = []

for region_name, cols in region_columns.items():

    print("\n" + "-" * 65)
    print(f"TRAINING: {region_name}")
    print(f"Number of bands: {len(cols)}")
    print("-" * 65)

    region_predictions = []

    for fold in range(1, 6):

        train = df[df["Fold"] != fold]
        test = df[df["Fold"] == fold]

        X_train = train[cols].to_numpy(dtype=np.float64)
        y_train = train[LABEL].to_numpy(dtype=int)

        X_test = test[cols].to_numpy(dtype=np.float64)

        model = create_model()
        model.fit(X_train, y_train)

        # Leaf-level scores
        scores = model.decision_function(X_test)

        leaf_predictions = test[
            [GROUP, LABEL]
        ].copy()

        leaf_predictions["Score"] = scores

        # Aggregate leaf scores at pot level
        pot_predictions = (
            leaf_predictions
            .groupby(GROUP)
            .agg(
                y_true=(LABEL, "first"),
                y_score=("Score", "mean"),
            )
            .reset_index()
        )

        pot_predictions["y_pred"] = (
            pot_predictions["y_score"] >= 0
        ).astype(int)

        metrics = {
            "Model": region_name,
            "Fold": fold,
            "Bands": len(cols),
            "Accuracy": accuracy_score(
                pot_predictions["y_true"],
                pot_predictions["y_pred"],
            ),
            "Balanced_Accuracy": balanced_accuracy_score(
                pot_predictions["y_true"],
                pot_predictions["y_pred"],
            ),
            "F1": f1_score(
                pot_predictions["y_true"],
                pot_predictions["y_pred"],
                zero_division=0,
            ),
            "ROC_AUC": roc_auc_score(
                pot_predictions["y_true"],
                pot_predictions["y_score"],
            ),
        }

        fold_results.append(metrics)

        pot_predictions["Model"] = region_name
        pot_predictions["Fold"] = fold

        region_predictions.append(pot_predictions)

        print(
            f"Fold {fold}: "
            f"BA={metrics['Balanced_Accuracy']:.4f}, "
            f"F1={metrics['F1']:.4f}, "
            f"AUC={metrics['ROC_AUC']:.4f}"
        )

    all_predictions.extend(region_predictions)

# ============================================================
# POOLED METRICS
# ============================================================

print("\n" + "=" * 72)
print("FINAL POOLED POT-LEVEL RESULTS")
print("=" * 72)

pooled_rows = []

for prediction in all_predictions:

    # Each fold contributes predictions for different pots.
    # Aggregate these below by model.
    pass

prediction_df = pd.concat(
    all_predictions,
    ignore_index=True,
)

for model_name, group in prediction_df.groupby("Model"):

    metrics = {
        "Model": model_name,
        "Bands": len(region_columns[model_name]),
        "Pots": len(group),
        "Accuracy": accuracy_score(
            group["y_true"], group["y_pred"]
        ),
        "Balanced_Accuracy": balanced_accuracy_score(
            group["y_true"], group["y_pred"]
        ),
        "Precision": precision_score(
            group["y_true"], group["y_pred"],
            zero_division=0
        ),
        "Recall": recall_score(
            group["y_true"], group["y_pred"],
            zero_division=0
        ),
        "F1": f1_score(
            group["y_true"], group["y_pred"],
            zero_division=0
        ),
        "ROC_AUC": roc_auc_score(
            group["y_true"], group["y_score"]
        ),
    }

    pooled_rows.append(metrics)

    print(f"\n{model_name}")
    for key, value in metrics.items():
        if key != "Model":
            print(f"{key}: {value:.4f}" if isinstance(value, float)
                  else f"{key}: {value}")

# ============================================================
# FOLD STABILITY
# ============================================================

fold_df_out = pd.DataFrame(fold_results)

stability = (
    fold_df_out
    .groupby("Model")[
        ["Balanced_Accuracy", "F1", "ROC_AUC"]
    ]
    .agg(["mean", "std"])
)

print("\n" + "=" * 72)
print("FOLD STABILITY: MEAN AND STANDARD DEVIATION")
print("=" * 72)

print(stability.round(4).to_string())

# ============================================================
# SAVE
# ============================================================

summary_df = pd.DataFrame(pooled_rows)

summary_df.to_csv(
    OUTPUT_DIR / "vnir_region_pooled_metrics.csv",
    index=False,
)

fold_df_out.to_csv(
    OUTPUT_DIR / "vnir_region_fold_metrics.csv",
    index=False,
)

prediction_df.to_csv(
    OUTPUT_DIR / "vnir_region_pot_predictions.csv",
    index=False,
)

stability.to_csv(
    OUTPUT_DIR / "vnir_region_fold_stability.csv"
)

print("\n" + "=" * 72)
print("EXPERIMENT COMPLETED")
print("=" * 72)

print(f"Results saved in:\n{OUTPUT_DIR}")
