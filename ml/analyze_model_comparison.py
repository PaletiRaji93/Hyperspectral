
from pathlib import Path
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "artifacts" / "fair_model_comparison"

svm = pd.read_csv(
    OUTPUT / "vnir_svm_oof_pot_predictions.csv"
)

cnn = pd.read_csv(
    ROOT / "outputs" / "3dcnn" / "group_cv"
    / "oof_pot_predictions.csv"
)

comparison = svm[
    ["Pot", "y_true", "y_pred", "fold"]
].merge(
    cnn[["Pot", "y_pred"]],
    on="Pot",
    suffixes=("_svm", "_cnn"),
    validate="one_to_one"
)

comparison["svm_correct"] = (
    comparison["y_true"] == comparison["y_pred_svm"]
)

comparison["cnn_correct"] = (
    comparison["y_true"] == comparison["y_pred_cnn"]
)

svm_only_correct = (
    comparison["svm_correct"] &
    ~comparison["cnn_correct"]
).sum()

cnn_only_correct = (
    ~comparison["svm_correct"] &
    comparison["cnn_correct"]
).sum()

discordant = svm_only_correct + cnn_only_correct

print("=" * 65)
print("PAIRED SVM vs CNN ERROR ANALYSIS")
print("=" * 65)

print("\nSVM correct, CNN wrong:", svm_only_correct)
print("CNN correct, SVM wrong:", cnn_only_correct)

if discordant:
    result = binomtest(
        min(svm_only_correct, cnn_only_correct),
        discordant,
        p=0.5,
        alternative="two-sided"
    )
    print("Exact McNemar-style p-value:", round(result.pvalue, 5))
else:
    print("No discordant predictions; statistical test not applicable.")

print("\nPots where predictions differ:")

different = comparison[
    comparison["y_pred_svm"] != comparison["y_pred_cnn"]
]

print(
    different[
        [
            "Pot",
            "y_true",
            "y_pred_svm",
            "y_pred_cnn",
            "svm_correct",
            "cnn_correct"
        ]
    ].to_string(index=False)
)

print("\nSaved comparison:")
comparison.to_csv(
    OUTPUT / "paired_pot_predictions.csv",
    index=False
)

print(OUTPUT / "paired_pot_predictions.csv")
