
import pandas as pd
from pathlib import Path

output_dir = Path("outputs/3dcnn/group_cv")

# 1. Inspect pot predictions
pot_file = output_dir / "oof_pot_predictions.csv"
pot_df = pd.read_csv(pot_file)

print("\n" + "=" * 70)
print("POT-LEVEL PREDICTIONS")
print("=" * 70)

print("\nAll pot predictions:")
print(pot_df.to_string(index=False))

print("\nIncorrectly classified pots:")
incorrect_pots = pot_df[pot_df["y_true"] != pot_df["y_pred"]]
print(incorrect_pots.to_string(index=False))

# 2. Inspect leaf predictions
leaf_file = output_dir / "oof_leaf_predictions.csv"
leaf_df = pd.read_csv(leaf_file)

print("\n" + "=" * 70)
print("LEAF-LEVEL PREDICTIONS")
print("=" * 70)

print("\nIncorrectly classified leaves:")
incorrect_leaves = leaf_df[leaf_df["y_true"] != leaf_df["y_pred"]]
print(incorrect_leaves.to_string(index=False))

# 3. Inspect fold metrics
fold_file = output_dir / "fold_metrics.csv"
fold_df = pd.read_csv(fold_file)

print("\n" + "=" * 70)
print("FOLD METRICS")
print("=" * 70)
print(fold_df.to_string(index=False))

# 4. Inspect training history
history_file = output_dir / "training_history.csv"
history_df = pd.read_csv(history_file)

print("\n" + "=" * 70)
print("TRAINING HISTORY")
print("=" * 70)
print(history_df.to_string(index=False))

print("\nInspection completed successfully.")
