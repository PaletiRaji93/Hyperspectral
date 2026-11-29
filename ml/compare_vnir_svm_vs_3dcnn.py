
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

VNIR_FILE = (
    ROOT / "outputs" / "ml_datasets" / "vnir_ml_dataset.csv"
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
print("TERRASPECTRA: FAIR VNIR SVM vs 3D-CNN COMPARISON")
print("=" * 70)

df = pd.read_csv(VNIR_FILE)

patch_predictions = pd.read_csv(
    CNN_DIR / "oof_patch_predictions.csv"
)

cnn_pot_predictions = pd.read_csv(
    CNN_DIR / "oof_pot_predictions.csv"
)

features = [
    col for col in df.columns
    if col.startswith("mean_")
]

if not features:
    raise ValueError("No VNIR mean spectral features found.")

required_columns = [
    TARGET, GROUP, "Sample_ID", "Leaf"
]

for col in required_columns:
    if col not in df.columns:
        raise ValueError(f"Missing column: {col}")

if df.duplicated(["Sample_ID", "Leaf"]).any():
    raise ValueError("Duplicate leaf records found.")

if df[GROUP].duplicated().all():
    raise ValueError("Unexpected pot grouping issue.")

X = df[features].apply(pd.to_numeric, errors="coerce")
y = df[TARGET].astype(int)
groups = df[GROUP]

if X.isna().any().any():
    raise ValueError("Missing values found in VNIR features.")

if not np.isfinite(X.to_numpy(dtype=float)).all():
    raise ValueError("Infinite feature values found.")

if set(y.unique()) != {0, 1}:
    raise ValueError("Expected binary disease labels 0 and 1.")

print(f"\nVNIR leaf records: {len(df)}")
print(f"VNIR spectral features: {len(features)}")
print(f"Unique pots: {groups.nunique()}")


# ============================================================
# GET EXACT CNN FOLD ASSIGNMENTS
# ============================================================

fold_map = (
    patch_predictions[["Pot", "fold"]]
    .drop_duplicates()
)

if fold_map["Pot"].duplicated().any():
    raise ValueError(
        "A pot appears in more than one CNN test fold."
    )

if set(fold_map["Pot"]) != set(groups.unique()):
    raise ValueError(
        "CNN and VNIR datasets do not contain identical pots."
    )

df = df.copy()
df["fold"] = df[GROUP].map(
    fold_map.set_index("Pot")["fold"]
)

if df["fold"].isna().any():
    raise ValueError("Some VNIR records have no CNN fold.")

print("\nVerified common CNN fold assignments:")
print(
    df.groupby("fold")[GROUP]
    .nunique()
)


# ============================================================
# TRAIN AND EVALUATE SVM
# ============================================================

all_svm_predictions = []
fold_results = []

for fold in sorted(df["fold"].unique()):

    print(f"\nTraining SVM - Fold {int(fold)}")

    train_df = df[df["fold"] != fold].copy()
    test_df = df[df["fold"] == fold].copy()

    train_pots = set(train_df[GROUP])
    test_pots = set(test_df[GROUP])

    if train_pots.intersection(test_pots):
        raise RuntimeError("Pot leakage detected.")

    X_train = train_df[features]
    y_train = train_df[TARGET].astype(int)

    X_test = test_df[features]
    y_test = test_df[TARGET].astype(int)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced"
        ))
    ])

    model.fit(X_train, y_train)

    # SVM decision scores, not probabilities.
    leaf_scores = model.decision_function(X_test)

    leaf_predictions = test_df[
        ["Sample_ID", "Pot", "Leaf", TARGET]
    ].copy()

    leaf_predictions["decision_score"] = leaf_scores

    # First aggregate leaf scores within each pot.
    pot_predictions = (
        leaf_predictions
        .groupby("Pot", as_index=False)
        .agg(
            y_true=(TARGET, "first"),
            svm_score=("decision_score", "mean")
        )
    )

    # SVM decision score threshold is zero.
    pot_predictions["y_pred"] = (
        pot_predictions["svm_score"] >= 0.0
    ).astype(int)

    pot_predictions["fold"] = int(fold)

    all_svm_predictions.append(pot_predictions)

    if pot_predictions["y_true"].nunique() < 2:
        raise ValueError(
            f"Fold {fold} test pots do not contain both classes."
        )

    fold_results.append({
        "fold": int(fold),
        "test_pots": len(pot_predictions),
        "balanced_accuracy": balanced_accuracy_score(
            pot_predictions["y_true"],
            pot_predictions["y_pred"]
        ),
        "f1": f1_score(
            pot_predictions["y_true"],
            pot_predictions["y_pred"],
            zero_division=0
        ),
        "roc_auc": roc_auc_score(
            pot_predictions["y_true"],
            pot_predictions["svm_score"]
        )
    })

    print(
        f"  Test pots: {len(pot_predictions)} | "
        f"Balanced accuracy: "
        f"{fold_results[-1]['balanced_accuracy']:.4f}"
    )


# ============================================================
# COMBINE SVM OUT-OF-FOLD PREDICTIONS
# ============================================================

svm_oof = pd.concat(
    all_svm_predictions,
    ignore_index=True
)

svm_oof.to_csv(
    OUTPUT_DIR / "vnir_svm_oof_pot_predictions.csv",
    index=False
)

pd.DataFrame(fold_results).to_csv(
    OUTPUT_DIR / "vnir_svm_fold_metrics.csv",
    index=False
)


# ============================================================
# PREPARE CNN POT PREDICTIONS
# ============================================================

cnn_fold_map = fold_map.set_index("Pot")["fold"]

cnn_pot_predictions = cnn_pot_predictions.copy()

cnn_pot_predictions["fold"] = (
    cnn_pot_predictions["Pot"].map(cnn_fold_map)
)

if cnn_pot_predictions["fold"].isna().any():
    raise ValueError("CNN pot predictions have missing folds.")

if set(cnn_pot_predictions["Pot"]) != set(svm_oof["Pot"]):
    raise ValueError(
        "SVM and CNN do not have identical test pots."
    )

cnn_pot_predictions = cnn_pot_predictions.sort_values("Pot")
svm_oof = svm_oof.sort_values("Pot")

if not np.array_equal(
    cnn_pot_predictions["y_true"].to_numpy(),
    svm_oof["y_true"].to_numpy()
):
    raise ValueError("SVM and CNN ground-truth labels differ.")


# ============================================================
# POT-LEVEL METRICS
# ============================================================

def calculate_metrics(name, y_true, y_pred, scores):

    return {
        "Model": name,
        "Pots": len(y_true),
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


svm_metrics = calculate_metrics(
    "VNIR_SVM",
    svm_oof["y_true"],
    svm_oof["y_pred"],
    svm_oof["svm_score"]
)

cnn_metrics = calculate_metrics(
    "VNIR_3D_CNN",
    cnn_pot_predictions["y_true"],
    cnn_pot_predictions["y_pred"],
    cnn_pot_predictions["infected_probability"]
)

comparison = pd.DataFrame([
    svm_metrics,
    cnn_metrics
])

comparison.to_csv(
    OUTPUT_DIR / "pot_level_model_comparison.csv",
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

print("\nConfusion matrices (actual rows, predicted columns):")

for _, row in comparison.iterrows():
    print(f"\n{row['Model']}:")
    print(row["Confusion_Matrix"])

print("\nSaved files:")
print(OUTPUT_DIR)

print("\nIMPORTANT:")
print(
    "Both models use the same held-out pots in the same five folds."
)
print(
    "SVM uses VNIR leaf-level mean spectra; CNN uses VNIR patches."
)
print(
    "SVM scores are decision scores, not calibrated probabilities."
)
print(
    "Results apply to this dataset and evaluation protocol only."
)

print("\nCOMPARISON COMPLETED")
