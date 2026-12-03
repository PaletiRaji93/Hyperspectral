
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from sklearn.feature_selection import (
    SelectKBest,
    f_classif,
    mutual_info_classif,
    RFE
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, LinearSVC
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "outputs/ml_datasets/"
    "multisensor_leaf_ml_dataset.csv"
)

FOLD_PATH = (
    ROOT / "outputs/3dcnn/group_cv/"
    "oof_patch_predictions.csv"
)

OUT_DIR = (
    ROOT / "artifacts/"
    "vnir_selection_methods"
)

OUT_DIR.mkdir(parents=True, exist_ok=True)

GROUP = "Pot"
LABEL = "Disease_Label"

CANDIDATE_K = [10, 20, 30, 50, 100, 216]

RANDOM_STATE = 42

# ============================================================
# LOAD DATA
# ============================================================

print("=" * 75)
print("VNIR FEATURE SELECTION METHOD COMPARISON")
print("=" * 75)

df = pd.read_csv(DATA_PATH)
fold_data = pd.read_csv(FOLD_PATH)

feature_cols = [
    c for c in df.columns
    if c.startswith("VNIR_mean_")
]

if len(feature_cols) != 216:
    raise ValueError(
        f"Expected 216 VNIR bands, found {len(feature_cols)}"
    )

if df[feature_cols].isna().any().any():
    raise ValueError("Missing VNIR feature values detected.")

if not np.isfinite(df[feature_cols].to_numpy()).all():
    raise ValueError("Non-finite VNIR values detected.")

if df.duplicated(["Sample_ID", "Leaf"]).any():
    raise ValueError("Duplicate leaf records detected.")

X = df[feature_cols].to_numpy(dtype=np.float64)
y = df[LABEL].to_numpy(dtype=int)

# Recover the exact existing outer-fold assignments.
# The OOF file uses lowercase 'fold'.
required_fold_columns = {"Pot", "fold"}

if not required_fold_columns.issubset(fold_data.columns):
    raise ValueError(
        "Expected Pot and fold columns in "
        f"{FOLD_PATH}. Found: {fold_data.columns.tolist()}"
    )

fold_map = (
    fold_data[["Pot", "fold"]]
    .drop_duplicates()
    .groupby("Pot")["fold"]
    .agg(
        lambda values: (
            values.iloc[0]
            if values.nunique() == 1
            else np.nan
        )
    )
)

if fold_map.isna().any():
    raise ValueError(
        "A pot has inconsistent fold assignments."
    )

df["Fold"] = df[GROUP].map(fold_map)

if df["Fold"].isna().any():
    missing = df.loc[
        df["Fold"].isna(), GROUP
    ].unique()

    raise ValueError(
        f"Pots missing fold assignments: {missing}"
    )

print("Leaves:", len(df))
print("Pots:", df[GROUP].nunique())
print("VNIR bands:", len(feature_cols))

print("\nFold distribution:")
print(
    df.groupby("Fold")[GROUP]
    .nunique()
    .to_string()
)

if df.groupby(GROUP)["Fold"].nunique().max() != 1:
    raise ValueError("A pot appears in multiple folds.")

# ============================================================
# FEATURE SELECTION
# ============================================================

def select_features(method, X_train, y_train, k):

    k = min(k, X_train.shape[1])

    if method == "ANOVA":

        selector = SelectKBest(
            score_func=f_classif,
            k=k
        )

    elif method == "MUTUAL_INFO":

        selector = SelectKBest(
            score_func=lambda a, b: mutual_info_classif(
                a,
                b,
                random_state=RANDOM_STATE
            ),
            k=k
        )

    elif method == "RFE":

        # Linear SVM provides coef_ for RFE feature ranking.
        # Scaling is fitted only on the current training fold.
        estimator = Pipeline([
            ("scaler", StandardScaler()),
            ("svm", LinearSVC(
                C=1.0,
                class_weight="balanced",
                dual="auto",
                max_iter=10000,
                random_state=RANDOM_STATE
            ))
        ])

        selector = RFE(
            estimator=estimator,
            n_features_to_select=k,
            step=0.2,
            importance_getter="named_steps.svm.coef_"
        )

    else:
        raise ValueError(
            f"Unknown feature-selection method: {method}"
        )

    selector.fit(X_train, y_train)

    return selector


# ============================================================
# POT-LEVEL AGGREGATION
# ============================================================

def aggregate_pots(test_df, scores):

    result = test_df[
        [GROUP, LABEL, "Fold"]
    ].copy()

    result["score"] = scores

    pot = (
        result.groupby(GROUP)
        .agg(
            y_true=(LABEL, "first"),
            score=("score", "mean"),
            Fold=("Fold", "first")
        )
        .reset_index()
    )

    pot["y_pred"] = (
        pot["score"] >= 0
    ).astype(int)

    return pot


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(pot):

    yt = pot["y_true"].to_numpy()
    yp = pot["y_pred"].to_numpy()
    scores = pot["score"].to_numpy()

    return {
        "Pots": len(pot),
        "Accuracy": accuracy_score(yt, yp),
        "Balanced_Accuracy": balanced_accuracy_score(yt, yp),
        "Precision": precision_score(
            yt, yp, zero_division=0
        ),
        "Recall": recall_score(
            yt, yp, zero_division=0
        ),
        "F1": f1_score(
            yt, yp, zero_division=0
        ),
        "ROC_AUC": roc_auc_score(yt, scores)
    }


# ============================================================
# EXPERIMENT
# ============================================================

methods = [
    "FULL_VNIR",
    "ANOVA",
    "MUTUAL_INFO",
    "RFE"
]

all_metrics = []
all_fold_metrics = []
all_predictions = []
all_selected = []

outer_folds = sorted(
    df["Fold"].unique()
)

for method in methods:

    candidate_counts = (
        [216]
        if method == "FULL_VNIR"
        else CANDIDATE_K
    )

    for k in candidate_counts:

        print("\n" + "-" * 65)
        print(f"METHOD: {method} | K={k}")
        print("-" * 65)

        fold_predictions = []

        for fold in outer_folds:

            train_mask = df["Fold"] != fold
            test_mask = df["Fold"] == fold

            X_train = X[train_mask]
            X_test = X[test_mask]

            y_train = y[train_mask]

            test_df = df.loc[test_mask].copy()

            # ------------------------------------------------
            # FEATURE SELECTION
            # ------------------------------------------------

            if method == "FULL_VNIR":

                selected_indices = np.arange(
                    X.shape[1]
                )

                X_train_selected = X_train
                X_test_selected = X_test

            else:

                selector = select_features(
                    method,
                    X_train,
                    y_train,
                    k
                )

                selected_indices = np.where(
                    selector.get_support()
                )[0]

                X_train_selected = selector.transform(
                    X_train
                )

                X_test_selected = selector.transform(
                    X_test
                )

            # ------------------------------------------------
            # CLASSIFIER
            # ------------------------------------------------

            model = Pipeline([
                ("scaler", StandardScaler()),
                ("svm", SVC(
                    kernel="rbf",
                    C=1.0,
                    gamma="scale",
                    class_weight="balanced"
                ))
            ])

            model.fit(
                X_train_selected,
                y_train
            )

            leaf_scores = model.decision_function(
                X_test_selected
            )

            # ------------------------------------------------
            # POT-LEVEL PREDICTIONS
            # ------------------------------------------------

            pot_predictions = aggregate_pots(
                test_df,
                leaf_scores
            )

            pot_predictions["Model"] = method
            pot_predictions["K"] = k

            fold_metrics = calculate_metrics(
                pot_predictions
            )

            fold_metrics["Model"] = method
            fold_metrics["K"] = k
            fold_metrics["Fold"] = fold

            all_fold_metrics.append(
                fold_metrics
            )

            fold_predictions.append(
                pot_predictions
            )

            # Record only training-fold-selected wavelengths.
            for idx in selected_indices:

                all_selected.append({
                    "Model": method,
                    "K": k,
                    "Fold": fold,
                    "Feature": feature_cols[idx],
                    "Wavelength_nm": float(
                        feature_cols[idx]
                        .replace("VNIR_mean_", "")
                        .replace("nm", "")
                    )
                })

            print(
                f"Fold {fold}: "
                f"BA={fold_metrics['Balanced_Accuracy']:.4f} "
                f"F1={fold_metrics['F1']:.4f} "
                f"AUC={fold_metrics['ROC_AUC']:.4f}"
            )

        # ----------------------------------------------------
        # POOLED OUTER-FOLD RESULTS
        # ----------------------------------------------------

        pooled = pd.concat(
            fold_predictions,
            ignore_index=True
        )

        if pooled[GROUP].duplicated().any():
            raise ValueError(
                "Duplicate pot predictions detected."
            )

        if len(pooled) != df[GROUP].nunique():
            raise ValueError(
                "Expected exactly one prediction per pot."
            )

        metrics = calculate_metrics(pooled)

        metrics["Model"] = method
        metrics["K"] = k

        all_metrics.append(metrics)

        pooled["Model"] = method
        pooled["K"] = k

        all_predictions.append(pooled)

        print("\nPooled pot-level results:")

        for metric, value in metrics.items():
            print(f"{metric}: {value}")


# ============================================================
# SAVE RESULTS
# ============================================================

metrics_df = pd.DataFrame(all_metrics)
fold_df = pd.DataFrame(all_fold_metrics)

predictions_df = pd.concat(
    all_predictions,
    ignore_index=True
)

selected_df = pd.DataFrame(all_selected)

metrics_df.to_csv(
    OUT_DIR / "selection_method_pooled_metrics.csv",
    index=False
)

fold_df.to_csv(
    OUT_DIR / "selection_method_fold_metrics.csv",
    index=False
)

predictions_df.to_csv(
    OUT_DIR / "selection_method_pot_predictions.csv",
    index=False
)

selected_df.to_csv(
    OUT_DIR / "selected_features_by_fold.csv",
    index=False
)

frequency = (
    selected_df.groupby(
        ["Model", "K", "Feature", "Wavelength_nm"]
    )
    .agg(
        Selected_Folds=("Fold", "nunique")
    )
    .reset_index()
)

frequency.to_csv(
    OUT_DIR / "selection_frequency.csv",
    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("FINAL POOLED POT-LEVEL COMPARISON")
print("=" * 75)

print(
    metrics_df[
        [
            "Model",
            "K",
            "Balanced_Accuracy",
            "F1",
            "ROC_AUC"
        ]
    ]
    .sort_values(
        "Balanced_Accuracy",
        ascending=False
    )
    .round(4)
    .to_string(index=False)
)

print("\nResults saved to:")
print(OUT_DIR)

print("\nEXPERIMENT COMPLETED")
