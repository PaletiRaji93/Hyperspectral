
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "outputs/ml_datasets/multisensor_leaf_ml_dataset.csv"
FOLD_PATH = ROOT / "outputs/3dcnn/group_cv/oof_patch_predictions.csv"

OUTPUT_DIR = ROOT / "artifacts/nested_vnir_feature_selection"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

GROUP = "Pot"
LABEL = "Disease_Label"

CANDIDATE_K = [10, 20, 30, 50, 100, 216]

OUTER_FOLDS = 5
INNER_FOLDS = 3
RANDOM_STATE = 42

# ============================================================
# HELPERS
# ============================================================

def wavelength_from_column(column):
    value = column.replace("VNIR_mean_", "")
    value = value.replace("nm", "")
    return float(value)


def create_model(k):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("selector", SelectKBest(score_func=f_classif, k=k)),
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


def aggregate_to_pots(frame, scores):
    result = frame[[GROUP, LABEL]].copy()
    result["score"] = scores

    pot_result = (
        result.groupby(GROUP)
        .agg(
            y_true=(LABEL, "first"),
            y_score=("score", "mean"),
        )
        .reset_index()
    )

    pot_result["y_pred"] = (
        pot_result["y_score"] >= 0
    ).astype(int)

    return pot_result


def calculate_metrics(frame):
    y_true = frame["y_true"]
    y_pred = frame["y_pred"]
    y_score = frame["y_score"]

    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced_Accuracy": balanced_accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "F1": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "ROC_AUC": roc_auc_score(y_true, y_score),
    }


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 75)
print("NESTED POT-GROUPED VNIR FEATURE SELECTION")
print("=" * 75)

df = pd.read_csv(DATA_PATH)
fold_df = pd.read_csv(FOLD_PATH)

vnir_cols = sorted(
    [
        c for c in df.columns
        if c.startswith("VNIR_mean_")
    ],
    key=wavelength_from_column,
)

if len(vnir_cols) != 216:
    raise ValueError(
        f"Expected 216 VNIR bands, found {len(vnir_cols)}"
    )

required = [GROUP, LABEL, "Sample_ID", "Leaf"]

for column in required:
    if column not in df.columns:
        raise ValueError(f"Missing column: {column}")

if df.duplicated(["Sample_ID", "Leaf"]).any():
    raise ValueError("Duplicate leaf records detected.")

if (df.groupby(GROUP)[LABEL].nunique() > 1).any():
    raise ValueError("Inconsistent labels within a pot.")

X = df[vnir_cols].to_numpy(dtype=np.float64)
y = df[LABEL].to_numpy(dtype=int)
groups = df[GROUP].to_numpy()

if not np.isfinite(X).all():
    raise ValueError("Non-finite VNIR values detected.")

print(f"Leaves: {len(df)}")
print(f"Pots: {df[GROUP].nunique()}")
print(f"VNIR bands: {len(vnir_cols)}")
print(f"Candidate feature counts: {CANDIDATE_K}")

# ============================================================
# LOAD THE EXISTING OUTER FOLD ASSIGNMENTS
# ============================================================

fold_col = next(
    (c for c in fold_df.columns if c.lower() == "fold"),
    None,
)

if fold_col is None or GROUP not in fold_df.columns:
    raise ValueError("Pot or Fold column missing from CNN OOF file.")

pot_folds = (
    fold_df[[GROUP, fold_col]]
    .drop_duplicates()
    .rename(columns={fold_col: "Fold"})
)

if pot_folds[GROUP].duplicated().any():
    raise ValueError("A pot has multiple outer fold assignments.")

if set(pot_folds["Fold"].unique()) != set(range(1, OUTER_FOLDS + 1)):
    raise ValueError("Unexpected outer fold numbers.")

if set(df[GROUP]) != set(pot_folds[GROUP]):
    raise ValueError("Dataset pots do not match the existing fold file.")

df = df.merge(
    pot_folds,
    on=GROUP,
    how="left",
    validate="many_to_one",
)

if df["Fold"].isna().any():
    raise ValueError("Missing outer fold assignments.")

# ============================================================
# NESTED GROUPED CROSS-VALIDATION
# ============================================================

outer_metrics = []
outer_predictions = []
selection_records = []
inner_records = []

for outer_fold in range(1, OUTER_FOLDS + 1):

    print("\n" + "=" * 75)
    print(f"OUTER FOLD {outer_fold}")
    print("=" * 75)

    train_df = df[df["Fold"] != outer_fold].copy()
    test_df = df[df["Fold"] == outer_fold].copy()

    X_train = train_df[vnir_cols].to_numpy(dtype=np.float64)
    y_train = train_df[LABEL].to_numpy(dtype=int)
    groups_train = train_df[GROUP].to_numpy()

    X_test = test_df[vnir_cols].to_numpy(dtype=np.float64)

    print(
        f"Training pots: {train_df[GROUP].nunique()} | "
        f"Test pots: {test_df[GROUP].nunique()}"
    )

    # --------------------------------------------------------
    # INNER CV: SELECT THE NUMBER OF BANDS
    # --------------------------------------------------------

    inner_cv = StratifiedGroupKFold(
        n_splits=INNER_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    inner_splits = list(
        inner_cv.split(X_train, y_train, groups_train)
    )

    candidate_results = []

    for k in CANDIDATE_K:

        fold_scores = []

        for inner_fold, (inner_train_idx, inner_val_idx) in enumerate(
            inner_splits, start=1
        ):

            model = create_model(k)

            model.fit(
                X_train[inner_train_idx],
                y_train[inner_train_idx],
            )

            validation_frame = train_df.iloc[
                inner_val_idx
            ][[GROUP, LABEL]].copy()

            validation_scores = model.decision_function(
                X_train[inner_val_idx]
            )

            pot_validation = aggregate_to_pots(
                validation_frame,
                validation_scores,
            )

            inner_ba = balanced_accuracy_score(
                pot_validation["y_true"],
                pot_validation["y_pred"],
            )

            fold_scores.append(inner_ba)

            inner_records.append({
                "Outer_Fold": outer_fold,
                "Inner_Fold": inner_fold,
                "K": k,
                "Balanced_Accuracy": inner_ba,
            })

        mean_inner_ba = float(np.mean(fold_scores))

        candidate_results.append({
            "K": k,
            "Mean_Inner_BA": mean_inner_ba,
            "Inner_BA_Std": float(np.std(fold_scores, ddof=1)),
        })

        print(
            f"K={k:3d} | "
            f"Inner BA={mean_inner_ba:.4f} | "
            f"SD={np.std(fold_scores, ddof=1):.4f}"
        )

    candidate_df = pd.DataFrame(candidate_results)

    # Prefer fewer features when inner scores tie.
    candidate_df = candidate_df.sort_values(
        ["Mean_Inner_BA", "K"],
        ascending=[False, True],
    )

    best_k = int(candidate_df.iloc[0]["K"])

    print(f"\nSelected feature count: {best_k}")

    # --------------------------------------------------------
    # REFIT USING ALL OUTER TRAINING POTS
    # --------------------------------------------------------

    final_model = create_model(best_k)

    final_model.fit(X_train, y_train)

    test_scores = final_model.decision_function(X_test)

    pot_test = aggregate_to_pots(
        test_df[[GROUP, LABEL]],
        test_scores,
    )

    metrics = calculate_metrics(pot_test)

    metrics["Outer_Fold"] = outer_fold
    metrics["Selected_K"] = best_k
    metrics["Train_Pots"] = train_df[GROUP].nunique()
    metrics["Test_Pots"] = test_df[GROUP].nunique()

    outer_metrics.append(metrics)

    pot_test["Outer_Fold"] = outer_fold
    pot_test["Selected_K"] = best_k

    outer_predictions.append(pot_test)

    # --------------------------------------------------------
    # RECORD SELECTED WAVELENGTHS
    # --------------------------------------------------------

    selector = final_model.named_steps["selector"]

    selected_indices = np.flatnonzero(selector.get_support())

    for index in selected_indices:
        selection_records.append({
            "Outer_Fold": outer_fold,
            "Feature": vnir_cols[index],
            "Wavelength_nm": wavelength_from_column(
                vnir_cols[index]
            ),
        })

    print("\nOuter test results:")

    for metric, value in metrics.items():
        if metric not in [
            "Outer_Fold", "Selected_K",
            "Train_Pots", "Test_Pots"
        ]:
            print(f"{metric}: {value:.4f}")

# ============================================================
# COMBINE OUTER TEST PREDICTIONS
# ============================================================

metrics_df = pd.DataFrame(outer_metrics)
predictions_df = pd.concat(
    outer_predictions,
    ignore_index=True,
)

if predictions_df[GROUP].duplicated().any():
    raise ValueError("A pot has multiple outer test predictions.")

pooled_metrics = calculate_metrics(predictions_df)

print("\n" + "=" * 75)
print("NESTED CV POOLED OUTER TEST RESULTS")
print("=" * 75)

for metric, value in pooled_metrics.items():
    print(f"{metric}: {value:.4f}")

print("\nSelected feature count in each outer fold:")
print(
    metrics_df[
        ["Outer_Fold", "Selected_K"]
    ].to_string(index=False)
)

# ============================================================
# FEATURE SELECTION FREQUENCY
# ============================================================

selection_df = pd.DataFrame(selection_records)

frequency_df = (
    selection_df
    .groupby(["Feature", "Wavelength_nm"])
    .size()
    .reset_index(name="Selected_Folds")
    .sort_values(
        ["Selected_Folds", "Wavelength_nm"],
        ascending=[False, True],
    )
)

print("\nMost frequently selected wavelengths:")

print(
    frequency_df.head(30).to_string(index=False)
)

# ============================================================
# SAVE RESULTS
# ============================================================

metrics_df.to_csv(
    OUTPUT_DIR / "nested_outer_fold_metrics.csv",
    index=False,
)

predictions_df.to_csv(
    OUTPUT_DIR / "nested_outer_pot_predictions.csv",
    index=False,
)

pd.DataFrame(inner_records).to_csv(
    OUTPUT_DIR / "nested_inner_fold_results.csv",
    index=False,
)

selection_df.to_csv(
    OUTPUT_DIR / "selected_wavelengths_by_outer_fold.csv",
    index=False,
)

frequency_df.to_csv(
    OUTPUT_DIR / "wavelength_selection_frequency.csv",
    index=False,
)

pd.DataFrame([pooled_metrics]).to_csv(
    OUTPUT_DIR / "nested_pooled_metrics.csv",
    index=False,
)

print("\n" + "=" * 75)
print("NESTED FEATURE SELECTION COMPLETED")
print("=" * 75)
print(f"Results saved to:\n{OUTPUT_DIR}")
