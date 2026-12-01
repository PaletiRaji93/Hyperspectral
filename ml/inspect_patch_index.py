
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "outputs" / "3dcnn" / "vnir_patch_index.csv"

df = pd.read_csv(path)

print("=" * 65)
print("VNIR PATCH INDEX DIAGNOSTICS")
print("=" * 65)

print("\n1. Columns:")
print(df.columns.tolist())

print("\n2. First five rows:")
print(df.head().to_string(index=False))

print("\n3. Unique values:")
for col in ["Pot", "Sample_ID", "Leaf", "Treatment", "Disease_Label"]:
    if col in df.columns:
        print(f"{col}: {df[col].nunique()}")

print("\n4. Unique physical leaves:")
if {"Sample_ID", "Leaf"}.issubset(df.columns):
    unique_leaves = df[["Sample_ID", "Leaf"]].drop_duplicates()
    print("Unique Sample_ID + Leaf combinations:", len(unique_leaves))
    print(unique_leaves.head(15).to_string(index=False))

print("\n5. Patches per class:")
print(df["Disease_Label"].value_counts().sort_index())

print("\n6. Pots per disease class:")
print(
    df.groupby("Disease_Label")["Pot"]
      .nunique()
)

print("\n7. Pots containing multiple disease labels:")
pot_label_counts = df.groupby("Pot")["Disease_Label"].nunique()
print(pot_label_counts.value_counts().sort_index())

print("\n8. Patches per pot:")
print(df.groupby("Pot").size().describe())

print("\n9. Patches per physical leaf:")
if {"Sample_ID", "Leaf"}.issubset(df.columns):
    leaf_counts = df.groupby(["Sample_ID", "Leaf"]).size()
    print(leaf_counts.describe())

print("\nDiagnostics completed.")
