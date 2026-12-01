
from pathlib import Path

import pandas as pd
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
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "outputs" / "ml_datasets"
    / "multisensor_leaf_ml_dataset.csv"
)

PREDICTION_PATH = (
    ROOT / "artifacts" / "vnir_contiguous_regions"
    / "paired_model_pot_comparison.csv"
)

OUTPUT_DIR = ROOT / "artifacts" / "vnir_contiguous_regions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 75)
print("VNIR MODEL PERFORMANCE BY GENOTYPE")
print("=" * 75)

data = pd.read_csv(DATA_PATH)
predictions = pd.read_csv(PREDICTION_PATH)

required_data = {"Pot", "Genotype"}
required_predictions = {
    "Pot",
    "True_Label_Full",
    "Predicted_Label_Full",
    "Predicted_Label_Compact",
    "Score_Full",
    "Score_Compact",
}

if not required_data.issubset(data.columns):
    raise ValueError(
        f"Dataset is missing columns: "
        f"{required_data - set(data.columns)}"
    )

if not required_predictions.issubset(predictions.columns):
    raise ValueError(
        f"Prediction file is missing columns: "
        f"{required_predictions - set(predictions.columns)}"
    )


# ============================================================
# BUILD POT-LEVEL GENOTYPE TABLE
# ============================================================

pot_metadata = (
    data[["Pot", "Genotype"]]
    .drop_duplicates()
    .copy()
)

if pot_metadata["Pot"].duplicated().any():
    raise ValueError("A pot has multiple genotype assignments.")

predictions = predictions.merge(
    pot_metadata,
    on="Pot",
    how="left",
    validate="one_to_one",
)

if predictions["Genotype"].isna().any():
    raise ValueError("Some predicted pots have no genotype metadata.")

print("\nPots by genotype:")
print(
    predictions.groupby("Genotype")["Pot"]
    .nunique()
    .to_string()
)


# ============================================================
# CHECK CLASS DISTRIBUTION
# ============================================================

print("\nTrue class distribution by genotype:")

class_distribution = (
    predictions.groupby(["Genotype", "True_Label_Full"])
    ["Pot"]
    .nunique()
    .unstack(fill_value=0)
)

print(class_distribution)


# ============================================================
# EVALUATE EACH MODEL BY GENOTYPE
# ============================================================

models = {
    "FULL_VNIR": {
        "prediction": "Predicted_Label_Full",
        "score": "Score_Full",
    },
    "VNIR_600_750": {
        "prediction": "Predicted_Label_Compact",
        "score": "Score_Compact",
    },
}

all_results = []
all_errors = []

for genotype in sorted(predictions["Genotype"].unique()):

    subset = predictions[
        predictions["Genotype"] == genotype
    ].copy()

    y_true = subset["True_Label_Full"].astype(int)

    print("\n" + "=" * 75)
    print("GENOTYPE:", genotype)
    print("Number of pots:", len(subset))
    print("=" * 75)

    for model_name, columns in models.items():

        y_pred = subset[columns["prediction"]].astype(int)
        y_score = subset[columns["score"]].astype(float)

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1],
        )

        metrics = {
            "Genotype": genotype,
            "Model": model_name,
            "Number_of_Pots": len(subset),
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
            "ROC_AUC": (
                roc_auc_score(y_true, y_score)
                if y_true.nunique() == 2
                else float("nan")
            ),
            "TN": int(cm[0, 0]),
            "FP": int(cm[0, 1]),
            "FN": int(cm[1, 0]),
            "TP": int(cm[1, 1]),
        }

        all_results.append(metrics)

        print(f"\nModel: {model_name}")
        print(f"Accuracy:          {metrics['Accuracy']:.4f}")
        print(
            f"Balanced accuracy: "
            f"{metrics['Balanced_Accuracy']:.4f}"
        )
        print(f"Precision:         {metrics['Precision']:.4f}")
        print(f"Recall:            {metrics['Recall']:.4f}")
        print(f"F1:                {metrics['F1']:.4f}")
        print(f"ROC-AUC:           {metrics['ROC_AUC']:.4f}")

        print("\nConfusion matrix:")
        print(cm)

        # Save individual errors for inspection.
        errors = subset[y_pred != y_true].copy()

        for _, row in errors.iterrows():
            all_errors.append({
                "Genotype": genotype,
                "Model": model_name,
                "Pot": row["Pot"],
                "True_Label": int(row["True_Label_Full"]),
                "Predicted_Label": int(
                    row[columns["prediction"]]
                ),
                "Decision_Score": float(row[columns["score"]]),
            })


# ============================================================
# SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(all_results)
errors_df = pd.DataFrame(all_errors)

results_path = OUTPUT_DIR / "genotype_performance_metrics.csv"
errors_path = OUTPUT_DIR / "genotype_misclassified_pots.csv"
distribution_path = OUTPUT_DIR / "genotype_class_distribution.csv"

results_df.to_csv(results_path, index=False)
errors_df.to_csv(errors_path, index=False)
class_distribution.to_csv(distribution_path)

print("\n" + "=" * 75)
print("FINAL GENOTYPE COMPARISON")
print("=" * 75)

print(
    results_df[
        [
            "Genotype",
            "Model",
            "Number_of_Pots",
            "Balanced_Accuracy",
            "F1",
            "ROC_AUC",
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)

print("\nSaved files:")
print(results_path)
print(errors_path)
print(distribution_path)

print("\nGenotype analysis completed successfully.")
