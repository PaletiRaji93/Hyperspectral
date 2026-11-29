
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.feature_selection import SelectKBest, f_classif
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

DATA_PATH = ROOT / "outputs/ml_datasets/multisensor_leaf_ml_dataset.csv"
FOLD_PATH = ROOT / "outputs/3dcnn/group_cv/oof_patch_predictions.csv"

OUTPUT_DIR = ROOT / "artifacts/vnir_feature_selection"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

GROUP = "Pot"
LABEL = "Disease_Label"

K_VALUES = [10, 20, 30, 50, 75, 100, 150, 216]

# ============================================================
# LOAD DATA
# ============================================================

print("=" * 72)
print("VNIR FOLD-WISE FEATURE SELECTION EXPERIMENT")
print("=" * 72)

df = pd.read_csv(DATA_PATH)
fold_df = pd.read_csv(FOLD_PATH)

vnir_cols = [
    c for c in df.columns
    if c.startswith("VNIR_mean_")
]

if len(vnir_cols) != 216:
    raise ValueError(f"Expected 216 VNIR bands, found {len(vnir_cols)}")

# Sort by wavelength
def wavelength_from_column(col):
    return float(
        col.replace("VNIR_mean_", "").replace("nm", "")
    )

vnir_cols = sorted(vnir_cols, key=wavelength_from_column)

X = df[vnir_cols].to_numpy(dtype=np.float64)

if not np.isfinite(X).all():
    raise ValueError("VNIR features contain non-finite values.")

# ============================================================
# RECOVER EXACT POT FOLDS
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
    raise ValueError("A pot has multiple fold assignments.")

df = df.merge(
    pot_folds,
    on=GROUP,
    how="left",
    validate="many_to_one",
)

if df["Fold"].isna().any():
    raise ValueError("Some pots have no fold assignment.")

if set(df[LABEL].unique()) != {0, 1}:
    raise ValueError("Expected binary labels 0 and 1.")

if (df.groupby(GROUP)[LABEL].nunique() > 1).any():
    raise ValueError("Inconsistent labels within a pot.")

print(f"\nLeaves: {len(df)}")
print(f"Pots: {df[GROUP].nunique()}")
print(f"VNIR bands: {len(vnir_cols)}")
print(f"K values: {K_VALUES}")

# ============================================================
# TRAINING AND FEATURE SELECTION
# ============================================================

fold_results = []
all_predictions = []
selection_records = []

for fold in range(1, 6):

    print("\n" + "-" * 65)
    print(f"OUTER FOLD {fold}")
    print("-" * 65)

    train = df[df["Fold"] != fold].copy()
    test = df[df["Fold"] == fold].copy()

    # Leaf-level training and testing matrices
    X_train = train[vnir_cols].to_numpy(dtype=np.float64)
    y_train = train[LABEL].to_numpy(dtype=int)

    X_test = test[vnir_cols].to_numpy(dtype=np.float64)

    # --------------------------------------------------------
    # Fit feature selector on POT-LEVEL TRAINING DATA ONLY
    # --------------------------------------------------------

    train_pot_features = (
        train.groupby(GROUP)[vnir_cols]
        .mean()
    )

    train_pot_labels = (
        train.groupby(GROUP)[LABEL]
        .first()
        .loc[train_pot_features.index]
        .to_numpy(dtype=int)
    )

    for k in K_VALUES:

        selector = SelectKBest(
            score_func=f_classif,
            k=k,
        )

        # Selector sees independent training-pot averages,
        # never the held-out test pots.
        selector.fit(
            train_pot_features.to_numpy(dtype=np.float64),
            train_pot_labels,
        )

        selected_indices = selector.get_support(indices=True)
        selected_features = [
            vnir_cols[i] for i in selected_indices
        ]

        X_train_selected = X_train[:, selected_indices]
        X_test_selected = X_test[:, selected_indices]

        # Record wavelength selection frequency
        for feature in selected_features:
            selection_records.append({
                "Fold": fold,
                "K": k,
                "Feature": feature,
                "Wavelength_nm": wavelength_from_column(feature),
            })

        # ----------------------------------------------------
        # SVM
        # ----------------------------------------------------

        model = Pipeline([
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

        model.fit(X_train_selected, y_train)

        leaf_scores = model.decision_function(X_test_selected)

        leaf_predictions = test[
            [GROUP, LABEL]
        ].copy()

        leaf_predictions["Score"] = leaf_scores

        # Aggregate leaves into pots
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

        pot_predictions["Fold"] = fold
        pot_predictions["K"] = k

        metrics = {
            "Fold": fold,
            "K": k,
            "Bands": len(selected_indices),
            "Accuracy": accuracy_score(
                pot_predictions["y_true"],
                pot_predictions["y_pred"],
            ),
            "Balanced_Accuracy": balanced_accuracy_score(
                pot_predictions["y_true"],
                pot_predictions["y_pred"],
            ),
            "Precision": precision_score(
                pot_predictions["y_true"],
                pot_predictions["y_pred"],
                zero_division=0,
            ),
            "Recall": recall_score(
                pot_predictions["y_true"],
                pot_predictions["y_pred"],
                zero_division=0,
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

        pot_predictions["Model"] = f"TOP_{k}"

        all_predictions.append(pot_predictions)

        print(
            f"Top {k:3d} bands | "
            f"BA={metrics['Balanced_Accuracy']:.4f} | "
            f"F1={metrics['F1']:.4f} | "
            f"AUC={metrics['ROC_AUC']:.4f}"
        )

# ============================================================
# POOLED POT-LEVEL METRICS
# ============================================================

print("\n" + "=" * 72)
print("POOLED POT-LEVEL COMPARISON")
print("=" * 72)

prediction_df = pd.concat(
    all_predictions,
    ignore_index=True,
)

pooled_results = []

for k, group in prediction_df.groupby("K"):

    metrics = {
        "K": k,
        "Pots": len(group),
        "Accuracy": accuracy_score(
            group["y_true"], group["y_pred"]
        ),
        "Balanced_Accuracy": balanced_accuracy_score(
            group["y_true"], group["y_pred"]
        ),
        "Precision": precision_score(
            group["y_true"], group["y_pred"],
            zero_division=0,
        ),
        "Recall": recall_score(
            group["y_true"], group["y_pred"],
            zero_division=0,
        ),
        "F1": f1_score(
            group["y_true"], group["y_pred"],
            zero_division=0,
        ),
        "ROC_AUC": roc_auc_score(
            group["y_true"], group["y_score"]
        ),
    }

    pooled_results.append(metrics)

summary_df = pd.DataFrame(pooled_results)

print(summary_df.round(4).to_string(index=False))

# ============================================================
# FOLD STABILITY
# ============================================================

fold_df_out = pd.DataFrame(fold_results)

stability = (
    fold_df_out
    .groupby("K")[
        ["Balanced_Accuracy", "F1", "ROC_AUC"]
    ]
    .agg(["mean", "std"])
)

print("\n" + "=" * 72)
print("FOLD STABILITY: MEAN AND STANDARD DEVIATION")
print("=" * 72)

print(stability.round(4).to_string())

# ============================================================
# FEATURE SELECTION FREQUENCY
# ============================================================

selection_df = pd.DataFrame(selection_records)

frequency = (
    selection_df
    .groupby(["K", "Feature", "Wavelength_nm"])
    .size()
    .reset_index(name="Selected_Folds")
)

frequency = frequency.sort_values(
    ["K", "Selected_Folds", "Wavelength_nm"],
    ascending=[True, False, True],
)

# ============================================================
# SAVE RESULTS
# ============================================================

summary_df.to_csv(
    OUTPUT_DIR / "feature_selection_pooled_metrics.csv",
    index=False,
)

fold_df_out.to_csv(
    OUTPUT_DIR / "feature_selection_fold_metrics.csv",
    index=False,
)

stability.to_csv(
    OUTPUT_DIR / "feature_selection_fold_stability.csv"
)

prediction_df.to_csv(
    OUTPUT_DIR / "feature_selection_pot_predictions.csv",
    index=False,
)

frequency.to_csv(
    OUTPUT_DIR / "selected_wavelength_frequency.csv",
    index=False,
)

print("\n" + "=" * 72)
print("FEATURE SELECTION EXPERIMENT COMPLETED")
print("=" * 72)

print(f"Results saved in:\n{OUTPUT_DIR}")
