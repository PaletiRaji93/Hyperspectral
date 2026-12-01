
from pathlib import Path
import re
import json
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

warnings.filterwarnings("ignore", category=UserWarning)


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "outputs" / "ml_datasets" / "multisensor_leaf_ml_dataset.csv"

FOLD_PATH = (
    ROOT / "outputs" / "3dcnn" / "group_cv" / "oof_patch_predictions.csv"
)

OUTPUT_DIR = ROOT / "artifacts" / "vnir_contiguous_regions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

REGIONS = {
    "VNIR_600_680": (600, 680),
    "VNIR_620_690": (620, 690),
    "VNIR_630_700": (630, 700),
    "VNIR_650_700": (650, 700),
    "VNIR_600_750": (600, 750),
    "VNIR_550_700": (550, 700),
    "FULL_VNIR": None,
}

RANDOM_STATE = 42

SVM_C = 1.0
SVM_GAMMA = "scale"


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def find_column(df, candidates, description):
    """Find a column using a list of possible names."""

    lookup = {str(col).lower(): col for col in df.columns}

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    raise ValueError(
        f"Could not find {description} column.\n"
        f"Tried: {candidates}\n"
        f"Available columns: {list(df.columns)}"
    )


def extract_wavelength(column_name):
    """Extract wavelength from names such as VNIR_mean_625.14nm."""

    value = str(column_name).replace("VNIR_mean_", "")
    value = value.replace("nm", "")

    match = re.search(r"\d+(?:\.\d+)?", value)

    if match is None:
        return None

    return float(match.group())


def convert_labels(series):
    """Convert common disease-label formats into 0 and 1."""

    if pd.api.types.is_numeric_dtype(series):
        values = pd.to_numeric(series, errors="coerce")

        unique_values = set(values.dropna().unique())

        if unique_values.issubset({0, 1}):
            return values.astype(int)

    text = series.astype(str).str.strip().str.lower()

    mapping = {
        "0": 0,
        "1": 1,
        "healthy": 0,
        "non-infected": 0,
        "non infected": 0,
        "non_infected": 0,
        "control": 0,
        "uninfected": 0,
        "infected": 1,
        "diseased": 1,
        "disease": 1,
    }

    converted = text.map(mapping)

    if converted.isna().any():
        unknown = sorted(text[converted.isna()].unique())
        raise ValueError(f"Unrecognized label values: {unknown}")

    return converted.astype(int)


def calculate_metrics(y_true, y_pred, y_score):
    """Calculate binary classification metrics."""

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
print("VNIR CONTIGUOUS WAVELENGTH REGION COMPARISON")
print("=" * 75)

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

if not FOLD_PATH.exists():
    raise FileNotFoundError(f"Fold file not found: {FOLD_PATH}")

df = pd.read_csv(DATA_PATH)
fold_df = pd.read_csv(FOLD_PATH)

print("\nDataset shape:", df.shape)
print("CNN OOF patch file shape:", fold_df.shape)


# ============================================================
# IDENTIFY COLUMNS
# ============================================================

pot_col = find_column(
    df, ["Pot", "Pot_ID", "pot_id"], "pot"
)

label_candidates = [
    "Disease_Label",
    "Label",
    "Disease",
    "Target",
    "y",
    "Treatment",
]

label_col = find_column(
    df, label_candidates, "disease label"
)

fold_pot_col = find_column(
    fold_df, ["Pot", "Pot_ID", "pot_id"], "pot in OOF file"
)

fold_col = find_column(
    fold_df, ["Fold", "fold", "Outer_Fold"], "fold"
)

print("\nDetected columns:")
print("Dataset pot column:", pot_col)
print("Dataset label column:", label_col)
print("OOF pot column:", fold_pot_col)
print("OOF fold column:", fold_col)


# ============================================================
# PREPARE LABELS AND POT IDS
# ============================================================

df = df.copy()
fold_df = fold_df.copy()

df["_Pot"] = df[pot_col].astype(str).str.strip()
df["_Label"] = convert_labels(df[label_col])

fold_df["_Pot"] = fold_df[fold_pot_col].astype(str).str.strip()
fold_df["_Fold"] = pd.to_numeric(
    fold_df[fold_col], errors="raise"
).astype(int)

# Every pot must belong to exactly one outer fold.
pot_fold_counts = fold_df.groupby("_Pot")["_Fold"].nunique()

if (pot_fold_counts != 1).any():
    bad_pots = pot_fold_counts[pot_fold_counts != 1]
    raise ValueError(
        "Some pots are assigned to multiple folds:\n"
        f"{bad_pots}"
    )

pot_folds = (
    fold_df[["_Pot", "_Fold"]]
    .drop_duplicates()
    .set_index("_Pot")["_Fold"]
    .to_dict()
)

df["_Fold"] = df["_Pot"].map(pot_folds)

if df["_Fold"].isna().any():
    missing_pots = sorted(
        df.loc[df["_Fold"].isna(), "_Pot"].unique()
    )
    raise ValueError(
        "Some dataset pots are missing from the CNN fold assignments: "
        f"{missing_pots}"
    )

df["_Fold"] = df["_Fold"].astype(int)

# Check that each pot has only one disease label.
pot_label_counts = df.groupby("_Pot")["_Label"].nunique()

if (pot_label_counts != 1).any():
    raise ValueError("At least one pot has inconsistent disease labels.")

# Check that the fold assignment and label agree with the OOF data.
print("\nPot-level fold distribution:")
print(
    df[["_Pot", "_Fold"]]
    .drop_duplicates()["_Fold"]
    .value_counts()
    .sort_index()
)

print("\nPot-level class distribution:")
print(
    df[["_Pot", "_Label"]]
    .drop_duplicates()["_Label"]
    .value_counts()
    .sort_index()
)


# ============================================================
# IDENTIFY VNIR FEATURES
# ============================================================

vnir_columns = [
    col for col in df.columns
    if str(col).startswith("VNIR_mean_")
]

if not vnir_columns:
    raise ValueError("No VNIR_mean_ feature columns were found.")

wavelength_map = {}

for col in vnir_columns:
    wavelength = extract_wavelength(col)

    if wavelength is not None:
        wavelength_map[col] = wavelength

if len(wavelength_map) != len(vnir_columns):
    missing = sorted(set(vnir_columns) - set(wavelength_map))
    raise ValueError(
        f"Could not parse wavelengths from these columns: {missing}"
    )

print("\nTotal VNIR features:", len(wavelength_map))
print(
    "Wavelength range:",
    f"{min(wavelength_map.values()):.2f}–"
    f"{max(wavelength_map.values()):.2f} nm"
)


# ============================================================
# VALIDATE LEAF-LEVEL DATA
# ============================================================

# The supplied dataset should contain one row per leaf.
leaf_identity_candidates = [
    ["Sample_ID", "Leaf"],
    ["Sample_ID", "Leaf_ID"],
    ["Sample_ID", "Leaf_Number"],
]

leaf_identity = None

for candidates in leaf_identity_candidates:
    if all(col in df.columns for col in candidates):
        leaf_identity = candidates
        break

if leaf_identity is not None:
    duplicate_count = df.duplicated(
        subset=["_Pot"] + leaf_identity
    ).sum()

    if duplicate_count:
        raise ValueError(
            f"Found {duplicate_count} duplicate leaf records. "
            "Expected one row per leaf."
        )

print("Leaf identity columns:", leaf_identity)


# ============================================================
# RUN EXPERIMENT
# ============================================================

all_pooled_predictions = []
all_fold_metrics = []
region_summary = []

for region_name, wavelength_range in REGIONS.items():

    print("\n" + "=" * 75)
    print("REGION:", region_name)
    print("=" * 75)

    # Select features for the current wavelength range.
    if wavelength_range is None:
        selected_features = list(wavelength_map.keys())
    else:
        low, high = wavelength_range

        selected_features = [
            col for col, wavelength in wavelength_map.items()
            if low <= wavelength <= high
        ]

    selected_features = sorted(
        selected_features,
        key=lambda col: wavelength_map[col]
    )

    if len(selected_features) < 2:
        print("Skipping: insufficient selected features.")
        continue

    selected_wavelengths = [
        wavelength_map[col] for col in selected_features
    ]

    print("Number of bands:", len(selected_features))
    print(
        "Actual wavelength range:",
        f"{min(selected_wavelengths):.2f}–"
        f"{max(selected_wavelengths):.2f} nm"
    )

    X = df[selected_features].apply(
        pd.to_numeric, errors="coerce"
    )

    if X.isna().any().any():
        raise ValueError(
            f"Missing or non-numeric values found in {region_name}."
        )

    y = df["_Label"].to_numpy()
    pots = df["_Pot"].to_numpy()
    folds = df["_Fold"].to_numpy()

    region_predictions = []
    fold_results = []

    # --------------------------------------------------------
    # FIVE-FOLD POT-GROUPED EVALUATION
    # --------------------------------------------------------

    for fold_number in sorted(np.unique(folds)):

        train_mask = folds != fold_number
        test_mask = folds == fold_number

        X_train = X.loc[train_mask]
        X_test = X.loc[test_mask]

        y_train = y[train_mask]
        y_test = y[test_mask]

        train_pots = set(pots[train_mask])
        test_pots = set(pots[test_mask])

        if train_pots.intersection(test_pots):
            raise RuntimeError(
                f"Pot leakage detected in fold {fold_number}."
            )

        # Same SVM settings as the previous experiments.
        model = Pipeline([
            ("scaler", StandardScaler()),
            (
                "svm",
                SVC(
                    kernel="rbf",
                    C=SVM_C,
                    gamma=SVM_GAMMA,
                    class_weight="balanced",
                    probability=False,
                    random_state=RANDOM_STATE,
                ),
            ),
        ])

        # Train on leaf-level spectral features.
        model.fit(X_train, y_train)

        # Decision scores for test leaves.
        leaf_scores = model.decision_function(X_test)

        test_data = pd.DataFrame({
            "Pot": pots[test_mask],
            "True_Label": y_test,
            "Leaf_Score": leaf_scores,
        })

        # Aggregate leaf scores into one score per pot.
        pot_predictions = (
            test_data
            .groupby("Pot")
            .agg(
                True_Label=("True_Label", "first"),
                Score=("Leaf_Score", "mean"),
            )
            .reset_index()
        )

        # SVM decision threshold remains zero.
        pot_predictions["Predicted_Label"] = (
            pot_predictions["Score"] >= 0
        ).astype(int)

        pot_predictions["Fold"] = fold_number
        pot_predictions["Region"] = region_name
        pot_predictions["Number_of_Bands"] = len(selected_features)

        fold_metric = calculate_metrics(
            pot_predictions["True_Label"],
            pot_predictions["Predicted_Label"],
            pot_predictions["Score"],
        )

        fold_metric["Fold"] = fold_number
        fold_metric["Region"] = region_name
        fold_metric["Number_of_Bands"] = len(selected_features)
        fold_metric["Train_Pots"] = len(train_pots)
        fold_metric["Test_Pots"] = len(test_pots)

        fold_results.append(fold_metric)
        region_predictions.append(pot_predictions)

        print(
            f"Fold {fold_number}: "
            f"BA={fold_metric['Balanced_Accuracy']:.4f}, "
            f"F1={fold_metric['F1']:.4f}, "
            f"AUC={fold_metric['ROC_AUC']:.4f}"
        )

    # --------------------------------------------------------
    # COMBINE OUT-OF-FOLD POT PREDICTIONS
    # --------------------------------------------------------

    region_predictions_df = pd.concat(
        region_predictions,
        ignore_index=True
    )

    fold_metrics_df = pd.DataFrame(fold_results)

    pooled_metrics = calculate_metrics(
        region_predictions_df["True_Label"],
        region_predictions_df["Predicted_Label"],
        region_predictions_df["Score"],
    )

    cm = confusion_matrix(
        region_predictions_df["True_Label"],
        region_predictions_df["Predicted_Label"],
        labels=[0, 1],
    )

    pooled_metrics["Region"] = region_name
    pooled_metrics["Number_of_Bands"] = len(selected_features)
    pooled_metrics["Wavelength_Min_nm"] = min(selected_wavelengths)
    pooled_metrics["Wavelength_Max_nm"] = max(selected_wavelengths)
    pooled_metrics["TN"] = int(cm[0, 0])
    pooled_metrics["FP"] = int(cm[0, 1])
    pooled_metrics["FN"] = int(cm[1, 0])
    pooled_metrics["TP"] = int(cm[1, 1])

    region_summary.append(pooled_metrics)

    region_predictions_df["Number_of_Bands"] = len(selected_features)

    all_pooled_predictions.append(region_predictions_df)
    all_fold_metrics.append(fold_metrics_df)

    print("\nPooled pot-level results:")
    print(
        f"Accuracy:    {pooled_metrics['Accuracy']:.4f}\n"
        f"Balanced Acc:{pooled_metrics['Balanced_Accuracy']:.4f}\n"
        f"Precision:   {pooled_metrics['Precision']:.4f}\n"
        f"Recall:      {pooled_metrics['Recall']:.4f}\n"
        f"F1:          {pooled_metrics['F1']:.4f}\n"
        f"ROC-AUC:     {pooled_metrics['ROC_AUC']:.4f}"
    )

    print("\nConfusion matrix:")
    print(cm)

    print("\nFold mean ± standard deviation:")
    for metric in [
        "Balanced_Accuracy",
        "F1",
        "ROC_AUC",
    ]:
        print(
            f"{metric}: "
            f"{fold_metrics_df[metric].mean():.4f} ± "
            f"{fold_metrics_df[metric].std(ddof=1):.4f}"
        )


# ============================================================
# SAVE RESULTS
# ============================================================

summary_df = pd.DataFrame(region_summary)

fold_summary_df = pd.concat(
    all_fold_metrics,
    ignore_index=True
)

predictions_df = pd.concat(
    all_pooled_predictions,
    ignore_index=True
)

summary_df = summary_df.sort_values(
    "Balanced_Accuracy",
    ascending=False
)

summary_df.to_csv(
    OUTPUT_DIR / "contiguous_region_pooled_metrics.csv",
    index=False
)

fold_summary_df.to_csv(
    OUTPUT_DIR / "contiguous_region_fold_metrics.csv",
    index=False
)

predictions_df.to_csv(
    OUTPUT_DIR / "contiguous_region_pot_predictions.csv",
    index=False
)

# Save concise experiment configuration.
config = {
    "regions": {
        name: wavelength_range
        for name, wavelength_range in REGIONS.items()
    },
    "svm": {
        "kernel": "rbf",
        "C": SVM_C,
        "gamma": SVM_GAMMA,
        "class_weight": "balanced",
    },
    "evaluation": {
        "folds": 5,
        "grouping": "Pot",
        "training_unit": "Leaf",
        "evaluation_unit": "Pot",
        "aggregation": "Mean leaf decision score per pot",
        "decision_threshold": 0,
    },
}

with open(
    OUTPUT_DIR / "experiment_config.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(config, file, indent=4)

print("\n" + "=" * 75)
print("FINAL CONTIGUOUS REGION COMPARISON")
print("=" * 75)

display_columns = [
    "Region",
    "Number_of_Bands",
    "Balanced_Accuracy",
    "F1",
    "ROC_AUC",
]

print(
    summary_df[display_columns].to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}"
    )
)

print("\nResults saved to:")
print(OUTPUT_DIR)

print("\nExperiment completed successfully.")
