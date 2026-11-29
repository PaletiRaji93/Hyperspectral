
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
    confusion_matrix,
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "outputs" / "ml_datasets"
    / "multisensor_leaf_ml_dataset.csv"
)

CNN_DIR = ROOT / "outputs" / "3dcnn" / "group_cv"

OUTPUT_DIR = (
    ROOT / "artifacts" / "fair_model_comparison"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Disease_Label"
GROUP = "Pot"

RANDOM_STATE = 42


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("VNIR SVM vs VNIR + SWIR SVM")
print("=" * 70)

df = pd.read_csv(DATA_FILE)

vnir_features = [
    c for c in df.columns
    if c.startswith("VNIR_mean_")
]

swir_features = [
    c for c in df.columns
    if c.startswith("SWIR_mean_")
]

combined_features = vnir_features + swir_features

if len(vnir_features) != 216:
    raise ValueError(
        f"Expected 216 VNIR features, found {len(vnir_features)}"
    )

if len(swir_features) != 256:
    raise ValueError(
        f"Expected 256 SWIR features, found {len(swir_features)}"
    )

if df.duplicated(["Sample_ID", "Leaf"]).any():
    raise ValueError("Duplicate leaf records found.")

if df[TARGET].isna().any() or df[GROUP].isna().any():
    raise ValueError("Missing labels or pot IDs found.")

print("Leaf records:", len(df))
print("VNIR features:", len(vnir_features))
print("SWIR features:", len(swir_features))
print("Combined features:", len(combined_features))
print("Unique pots:", df[GROUP].nunique())


# ============================================================
# VERIFY FEATURE VALUES
# ============================================================

for name, features in [
    ("VNIR", vnir_features),
    ("SWIR", swir_features),
    ("Combined", combined_features)
]:
    X_check = df[features].apply(
        pd.to_numeric,
        errors="coerce"
    )

    if X_check.isna().any().any():
        raise ValueError(
            f"{name}: missing or non-numeric values found."
        )

    if not np.isfinite(
        X_check.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            f"{name}: infinite feature values found."
        )

    df[features] = X_check


# ============================================================
# VERIFY LABEL CONSISTENCY
# ============================================================

pot_label_counts = df.groupby(GROUP)[TARGET].nunique()

if (pot_label_counts > 1).any():
    raise ValueError("Conflicting labels within a pot.")

if set(df[TARGET].unique()) != {0, 1}:
    raise ValueError("Expected binary labels 0 and 1.")


# ============================================================
# LOAD EXACT CNN FOLD ASSIGNMENTS
# ============================================================

patch_predictions = pd.read_csv(
    CNN_DIR / "oof_patch_predictions.csv"
)

fold_map = (
    patch_predictions[["Pot", "fold"]]
    .drop_duplicates()
)

if fold_map["Pot"].duplicated().any():
    raise ValueError(
        "A pot belongs to multiple CNN test folds."
    )

if set(fold_map["Pot"]) != set(df[GROUP].unique()):
    raise ValueError(
        "Combined dataset and CNN pot assignments differ."
    )

df["fold"] = df[GROUP].map(
    fold_map.set_index("Pot")["fold"]
)

if df["fold"].isna().any():
    raise ValueError("Missing fold assignments.")

print("\nCommon fold assignments:")
print(df.groupby("fold")[GROUP].nunique())


# ============================================================
# MODEL FUNCTION
# ============================================================

def create_svm():

    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced"
        ))
    ])


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate_feature_set(model_name, features):

    print(f"\nTraining: {model_name}")

    all_predictions = []
    fold_metrics = []

    for fold in sorted(df["fold"].unique()):

        train_df = df[df["fold"] != fold].copy()
        test_df = df[df["fold"] == fold].copy()

        train_pots = set(train_df[GROUP])
        test_pots = set(test_df[GROUP])

        if train_pots.intersection(test_pots):
            raise RuntimeError("Pot leakage detected.")

        X_train = train_df[features]
        y_train = train_df[TARGET].astype(int)

        X_test = test_df[features]

        model = create_svm()
        model.fit(X_train, y_train)

        # Decision scores, not probabilities.
        scores = model.decision_function(X_test)

        leaf_results = test_df[
            ["Sample_ID", "Pot", "Leaf", TARGET]
        ].copy()

        leaf_results["decision_score"] = scores

        # Aggregate leaf scores into pot scores.
        pot_results = (
            leaf_results
            .groupby(GROUP, as_index=False)
            .agg(
                y_true=(TARGET, "first"),
                svm_score=("decision_score", "mean")
            )
        )

        pot_results["y_pred"] = (
            pot_results["svm_score"] >= 0
        ).astype(int)

        pot_results["fold"] = int(fold)
        pot_results["Model"] = model_name

        if pot_results["y_true"].nunique() < 2:
            raise ValueError(
                f"Fold {fold} does not contain both classes."
            )

        metrics = {
            "Model": model_name,
            "fold": int(fold),
            "test_pots": len(pot_results),
            "balanced_accuracy": balanced_accuracy_score(
                pot_results["y_true"],
                pot_results["y_pred"]
            ),
            "f1": f1_score(
                pot_results["y_true"],
                pot_results["y_pred"],
                zero_division=0
            ),
            "roc_auc": roc_auc_score(
                pot_results["y_true"],
                pot_results["svm_score"]
            )
        }

        fold_metrics.append(metrics)
        all_predictions.append(pot_results)

        print(
            f"  Fold {fold}: "
            f"BA={metrics['balanced_accuracy']:.4f}, "
            f"F1={metrics['f1']:.4f}, "
            f"AUC={metrics['roc_auc']:.4f}"
        )

    return (
        pd.concat(all_predictions, ignore_index=True),
        pd.DataFrame(fold_metrics)
    )


# ============================================================
# RUN BOTH MODELS
# ============================================================

vnir_oof, vnir_fold_metrics = evaluate_feature_set(
    "VNIR_SVM",
    vnir_features
)

combined_oof, combined_fold_metrics = evaluate_feature_set(
    "VNIR_SWIR_SVM",
    combined_features
)


# ============================================================
# POOLED POT-LEVEL METRICS
# ============================================================

def calculate_metrics(name, predictions):

    y_true = predictions["y_true"]
    y_pred = predictions["y_pred"]
    scores = predictions["svm_score"]

    return {
        "Model": name,
        "Pots": len(predictions),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced_Accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "F1": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "ROC_AUC": roc_auc_score(y_true, scores),
        "Confusion_Matrix": confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).tolist()
    }


comparison = pd.DataFrame([
    calculate_metrics("VNIR_SVM", vnir_oof),
    calculate_metrics("VNIR_SWIR_SVM", combined_oof)
])


# ============================================================
# SAVE RESULTS
# ============================================================

vnir_oof.to_csv(
    OUTPUT_DIR / "vnir_only_svm_pot_predictions.csv",
    index=False
)

combined_oof.to_csv(
    OUTPUT_DIR / "vnir_swir_svm_pot_predictions.csv",
    index=False
)

all_fold_metrics = pd.concat(
    [vnir_fold_metrics, combined_fold_metrics],
    ignore_index=True
)

all_fold_metrics.to_csv(
    OUTPUT_DIR / "vnir_swir_svm_fold_metrics.csv",
    index=False
)

comparison.to_csv(
    OUTPUT_DIR / "vnir_vs_multisensor_comparison.csv",
    index=False
)


# ============================================================
# PAIRED PREDICTION ANALYSIS
# ============================================================

paired = vnir_oof[
    ["Pot", "y_true", "y_pred"]
].merge(
    combined_oof[["Pot", "y_pred"]],
    on="Pot",
    suffixes=("_vnir", "_combined"),
    validate="one_to_one"
)

paired["vnir_correct"] = (
    paired["y_true"] == paired["y_pred_vnir"]
)

paired["combined_correct"] = (
    paired["y_true"] == paired["y_pred_combined"]
)

vnir_only_correct = int(
    (
        paired["vnir_correct"]
        & ~paired["combined_correct"]
    ).sum()
)

combined_only_correct = int(
    (
        ~paired["vnir_correct"]
        & paired["combined_correct"]
    ).sum()
)

paired.to_csv(
    OUTPUT_DIR / "vnir_vs_multisensor_paired.csv",
    index=False
)


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("FINAL POT-LEVEL COMPARISON")
print("=" * 70)

print(
    comparison[
        [
            "Model",
            "Pots",
            "Accuracy",
            "Balanced_Accuracy",
            "Precision",
            "Recall",
            "F1",
            "ROC_AUC"
        ]
    ].to_string(index=False)
)

print("\nConfusion matrices:")

for _, row in comparison.iterrows():
    print(f"\n{row['Model']}:")
    print(row["Confusion_Matrix"])

print("\nPaired prediction analysis:")
print("VNIR-only correct, combined wrong:", vnir_only_correct)
print("Combined correct, VNIR-only wrong:", combined_only_correct)

print("\nSaved results:")
print(OUTPUT_DIR)

print("\nCOMPARISON COMPLETED")
