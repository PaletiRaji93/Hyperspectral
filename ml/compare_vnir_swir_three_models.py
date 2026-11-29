
from pathlib import Path
import warnings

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

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "outputs/ml_datasets/multisensor_leaf_ml_dataset.csv"

FOLD_PATH = (
    ROOT
    / "outputs/3dcnn/group_cv/oof_patch_predictions.csv"
)

OUTPUT_DIR = ROOT / "artifacts/three_sensor_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

GROUP = "Pot"
LABEL = "Disease_Label"

MODEL_CONFIGS = {
    "VNIR_ONLY": ["VNIR_mean_"],
    "SWIR_ONLY": ["SWIR_mean_"],
    "VNIR_SWIR": ["VNIR_mean_", "SWIR_mean_"],
}

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_metrics(y_true, y_pred, y_score):
    return {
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
        "ROC_AUC": roc_auc_score(y_true, y_score),
    }


def make_svm():
    return Pipeline([
        ("scaler", StandardScaler()),
        (
            "svm",
            SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                class_weight="balanced",
                probability=False,
            ),
        ),
    ])


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

print("=" * 72)
print("VNIR vs SWIR vs VNIR+SWIR SVM COMPARISON")
print("=" * 72)

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

if not FOLD_PATH.exists():
    raise FileNotFoundError(f"Fold file not found: {FOLD_PATH}")

df = pd.read_csv(DATA_PATH)
fold_df = pd.read_csv(FOLD_PATH)

required = [GROUP, LABEL, "Sample_ID", "Leaf"]

for col in required:
    if col not in df.columns:
        raise ValueError(f"Missing required dataset column: {col}")

# Select sensor features
feature_columns = {}

for model_name, prefixes in MODEL_CONFIGS.items():
    cols = [
        col
        for col in df.columns
        if any(col.startswith(prefix) for prefix in prefixes)
    ]

    if not cols:
        raise ValueError(
            f"No features found for {model_name}: {prefixes}"
        )

    feature_columns[model_name] = cols

print(f"\nLeaf records: {len(df)}")
print(f"Unique pots: {df[GROUP].nunique()}")
print(f"VNIR features: {len(feature_columns['VNIR_ONLY'])}")
print(f"SWIR features: {len(feature_columns['SWIR_ONLY'])}")
print(f"Combined features: {len(feature_columns['VNIR_SWIR'])}")

# Check duplicate leaves
if df.duplicated(["Sample_ID", "Leaf"]).any():
    raise ValueError("Duplicate leaf records detected.")

# Check labels
if set(df[LABEL].unique()) != {0, 1}:
    raise ValueError("Expected binary labels 0 and 1.")

# Check one label per pot
if (df.groupby(GROUP)[LABEL].nunique() > 1).any():
    raise ValueError("A pot contains inconsistent disease labels.")

# Check feature values
for model_name, cols in feature_columns.items():
    values = df[cols].to_numpy(dtype=np.float64)

    if not np.isfinite(values).all():
        raise ValueError(
            f"Non-finite values found in {model_name} features."
        )

# ============================================================
# RECOVER EXACT CNN GROUPED FOLD ASSIGNMENTS
# ============================================================

if GROUP not in fold_df.columns:
    raise ValueError(
        f"'{GROUP}' column not found in CNN OOF predictions."
    )

fold_col = next(
    (c for c in fold_df.columns if c.lower() == "fold"),
    None,
)

if fold_col is None:
    raise ValueError(
        "Could not find the fold column in CNN OOF predictions."
    )

pot_folds = (
    fold_df[[GROUP, fold_col]]
    .drop_duplicates()
    .rename(columns={fold_col: "Fold"})
)

if pot_folds[GROUP].duplicated().any():
    raise ValueError(
        "A pot has multiple fold assignments in CNN OOF file."
    )

if set(pot_folds["Fold"].unique()) != {1, 2, 3, 4, 5}:
    raise ValueError("Expected exactly five folds numbered 1 to 5.")

if set(df[GROUP].unique()) != set(pot_folds[GROUP].unique()):
    raise ValueError(
        "Pot IDs in the dataset and CNN fold file do not match."
    )

df = df.merge(
    pot_folds,
    on=GROUP,
    how="left",
    validate="many_to_one",
)

print("\nCommon fold assignments:")
print(
    pot_folds.groupby("Fold")[GROUP]
    .nunique()
    .to_string()
)

# ============================================================
# TRAIN AND EVALUATE ALL THREE MODELS
# ============================================================

all_predictions = []
fold_results = []

for model_name, cols in feature_columns.items():

    print("\n" + "-" * 65)
    print(f"TRAINING: {model_name}")
    print("-" * 65)

    model_predictions = []

    for fold in range(1, 6):

        train_df = df[df["Fold"] != fold].copy()
        test_df = df[df["Fold"] == fold].copy()

        X_train = train_df[cols].to_numpy(dtype=np.float64)
        y_train = train_df[LABEL].to_numpy(dtype=int)

        X_test = test_df[cols].to_numpy(dtype=np.float64)
        y_test = test_df[LABEL].to_numpy(dtype=int)

        model = make_svm()
        model.fit(X_train, y_train)

        # Leaf-level decision scores
        leaf_scores = model.decision_function(X_test)

        leaf_output = test_df[
            [GROUP, LABEL, "Sample_ID", "Leaf"]
        ].copy()

        leaf_output["decision_score"] = leaf_scores
        leaf_output["Model"] = model_name
        leaf_output["Fold"] = fold

        # Aggregate leaf scores into pot-level scores
        pot_output = (
            leaf_output
            .groupby(GROUP)
            .agg(
                y_true=(LABEL, "first"),
                y_score=("decision_score", "mean"),
            )
            .reset_index()
        )

        # SVM decision score threshold
        pot_output["y_pred"] = (
            pot_output["y_score"] >= 0
        ).astype(int)

        pot_output["Model"] = model_name
        pot_output["Fold"] = fold

        metrics = get_metrics(
            pot_output["y_true"],
            pot_output["y_pred"],
            pot_output["y_score"],
        )

        metrics["Model"] = model_name
        metrics["Fold"] = fold
        metrics["Train_Pots"] = train_df[GROUP].nunique()
        metrics["Test_Pots"] = test_df[GROUP].nunique()

        fold_results.append(metrics)
        model_predictions.append(pot_output)

        print(
            f"Fold {fold}: "
            f"BA={metrics['Balanced_Accuracy']:.4f}, "
            f"F1={metrics['F1']:.4f}, "
            f"AUC={metrics['ROC_AUC']:.4f}"
        )

    predictions = pd.concat(
        model_predictions,
        ignore_index=True,
    )

    if predictions[GROUP].duplicated().any():
        raise ValueError(
            f"Duplicate pot predictions for {model_name}."
        )

    all_predictions.append(predictions)

# ============================================================
# POOLED POT-LEVEL COMPARISON
# ============================================================

print("\n" + "=" * 72)
print("FINAL POT-LEVEL COMPARISON")
print("=" * 72)

summary_rows = []

for predictions in all_predictions:

    model_name = predictions["Model"].iloc[0]

    metrics = get_metrics(
        predictions["y_true"],
        predictions["y_pred"],
        predictions["y_score"],
    )

    metrics["Model"] = model_name
    metrics["Pots"] = len(predictions)

    summary_rows.append(metrics)

    print(f"\n{model_name}")
    print("-" * 45)

    for metric, value in metrics.items():
        if metric not in ["Model", "Pots"]:
            print(f"{metric}: {value:.4f}")

    cm = confusion_matrix(
        predictions["y_true"],
        predictions["y_pred"],
        labels=[0, 1],
    )

    print("Confusion matrix:")
    print(cm)

summary_df = pd.DataFrame(summary_rows)

summary_df = summary_df[
    [
        "Model",
        "Pots",
        "Accuracy",
        "Balanced_Accuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC_AUC",
    ]
]

print("\n" + "=" * 72)
print("COMPARISON TABLE")
print("=" * 72)

print(summary_df.to_string(index=False))

# ============================================================
# PAIRED ERROR ANALYSIS
# ============================================================

print("\n" + "=" * 72)
print("PAIRED POT-LEVEL ERROR ANALYSIS")
print("=" * 72)

wide = None

for predictions in all_predictions:

    model_name = predictions["Model"].iloc[0]

    temp = predictions[
        [GROUP, "y_true", "y_pred", "y_score"]
    ].copy()

    temp = temp.rename(
        columns={
            "y_pred": f"{model_name}_pred",
            "y_score": f"{model_name}_score",
        }
    )

    if wide is None:
        wide = temp
    else:
        wide = wide.merge(
            temp,
            on=[GROUP, "y_true"],
            how="inner",
            validate="one_to_one",
        )

prediction_columns = [
    f"{name}_pred"
    for name in MODEL_CONFIGS
]

for col in prediction_columns:
    wide[col.replace("_pred", "_correct")] = (
        wide[col] == wide["y_true"]
    )

print("\nNumber of pots correctly classified by each model:")

for name in MODEL_CONFIGS:
    correct_col = f"{name}_correct"
    print(
        f"{name}: "
        f"{wide[correct_col].sum()}/{len(wide)}"
    )

# Compare each pair
pairwise_rows = []

model_names = list(MODEL_CONFIGS.keys())

for i in range(len(model_names)):
    for j in range(i + 1, len(model_names)):

        a = model_names[i]
        b = model_names[j]

        a_correct = wide[f"{a}_correct"]
        b_correct = wide[f"{b}_correct"]

        a_only = int((a_correct & ~b_correct).sum())
        b_only = int((~a_correct & b_correct).sum())

        pairwise_rows.append({
            "Model_A": a,
            "Model_B": b,
            "A_correct_B_wrong": a_only,
            "B_correct_A_wrong": b_only,
        })

        print(f"\n{a} vs {b}")
        print(f"{a} correct, {b} wrong: {a_only}")
        print(f"{b} correct, {a} wrong: {b_only}")

paired_df = pd.DataFrame(pairwise_rows)

# ============================================================
# SAVE RESULTS
# ============================================================

summary_df.to_csv(
    OUTPUT_DIR / "three_model_comparison.csv",
    index=False,
)

pd.DataFrame(fold_results).to_csv(
    OUTPUT_DIR / "three_model_fold_metrics.csv",
    index=False,
)

wide.to_csv(
    OUTPUT_DIR / "three_model_paired_predictions.csv",
    index=False,
)

for predictions in all_predictions:

    model_name = predictions["Model"].iloc[0]

    predictions.to_csv(
        OUTPUT_DIR / f"{model_name.lower()}_pot_predictions.csv",
        index=False,
    )

paired_df.to_csv(
    OUTPUT_DIR / "three_model_pairwise_errors.csv",
    index=False,
)

print("\n" + "=" * 72)
print("COMPARISON COMPLETED")
print("=" * 72)
print(f"Results saved in:\n{OUTPUT_DIR}")
