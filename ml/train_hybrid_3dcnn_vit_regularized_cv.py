
from pathlib import Path
import json
import random
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

PATCH_PATH = ROOT / "outputs" / "3dcnn" / "vnir_patches.npy"
INDEX_PATH = ROOT / "outputs" / "3dcnn" / "vnir_patch_index.csv"
OLD_OOF_PATH = ROOT / "outputs" / "3dcnn" / "group_cv" / "oof_patch_predictions.csv"

OUTPUT_DIR = ROOT / "artifacts" / "hybrid_3dcnn_vit_regularized_cv"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
EPOCHS = 40
BATCH_SIZE = 8
LEARNING_RATE = 0.0003
WEIGHT_DECAY = 0.001
PATIENCE = 8

NUM_WORKERS = 0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)


# ============================================================
# 2. LOAD DATA AND VERIFY EXISTING FOLD ASSIGNMENTS
# ============================================================

print("=" * 75)
print("TERRASPECTRA - HYBRID 3D-CNN + VIT GROUPED CROSS-VALIDATION")
print("=" * 75)

for path in [PATCH_PATH, INDEX_PATH, OLD_OOF_PATH]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

patches = np.load(PATCH_PATH, mmap_mode="r")
index = pd.read_csv(INDEX_PATH)
old_oof = pd.read_csv(OLD_OOF_PATH)

required = [
    "Patch_ID", "Sample_ID", "Pot",
    "Leaf", "Disease_Label"
]

for col in required:
    if col not in index.columns:
        raise ValueError(f"Missing column in patch index: {col}")

for col in ["Patch_ID", "Pot", "fold"]:
    if col not in old_oof.columns:
        raise ValueError(f"Missing column in old OOF predictions: {col}")

if len(patches) != len(index):
    raise ValueError("Patch count does not match index row count.")

if patches.shape[1:] != (216, 11, 11):
    raise ValueError(f"Unexpected patch shape: {patches.shape}")

if index["Patch_ID"].duplicated().any():
    raise ValueError("Duplicate Patch_ID values found in index.")

if old_oof["Patch_ID"].duplicated().any():
    raise ValueError("Duplicate Patch_ID values found in old OOF file.")

# Recover the exact outer test-fold assignment from old OOF results.
fold_map = old_oof.set_index("Patch_ID")["fold"]

if set(index["Patch_ID"]) != set(fold_map.index):
    raise ValueError(
        "Patch IDs in the current index do not exactly match "
        "the previous OOF predictions."
    )

index["fold"] = index["Patch_ID"].map(fold_map)

if index["fold"].isna().any():
    raise ValueError("Some patches do not have a fold assignment.")

# Every pot must belong to exactly one outer fold.
pot_fold_counts = index.groupby("Pot")["fold"].nunique()

if (pot_fold_counts != 1).any():
    raise ValueError("A pot appears in more than one outer fold.")

# Every pot must have a consistent disease label.
pot_label_counts = index.groupby("Pot")["Disease_Label"].nunique()

if (pot_label_counts != 1).any():
    raise ValueError("A pot contains multiple disease labels.")

# Verify the saved OOF labels match the current index.
old_labels = old_oof.set_index("Patch_ID")["y_true"]
current_labels = index.set_index("Patch_ID")["Disease_Label"]

if not np.array_equal(
    current_labels.loc[old_labels.index].to_numpy(),
    old_labels.to_numpy()
):
    raise ValueError("Old OOF labels do not match the current patch index.")

print(f"\nPatch shape: {patches.shape}")
print(f"Total patches: {len(index)}")
print(f"Unique pots: {index['Pot'].nunique()}")
print(
    "Unique physical leaves:",
    index[["Sample_ID", "Leaf"]].drop_duplicates().shape[0]
)
print(f"Device: {DEVICE}")

fold_values = sorted(index["fold"].unique())

if len(fold_values) != 5:
    raise ValueError(f"Expected five folds, found: {fold_values}")

print("\nRecovered outer fold assignments:")

for fold in fold_values:
    fold_pots = sorted(
        index.loc[index["fold"] == fold, "Pot"].unique()
    )
    print(f"Fold {fold}: {len(fold_pots)} test pots")


# ============================================================
# 3. NORMALIZATION - TRAINING DATA ONLY
# ============================================================

def calculate_normalization(patch_array, train_indices):
    n_bands = patch_array.shape[1]

    band_sum = np.zeros(n_bands, dtype=np.float64)
    band_sq_sum = np.zeros(n_bands, dtype=np.float64)

    pixel_count = 0
    chunk_size = 32

    for start in range(0, len(train_indices), chunk_size):

        batch_indices = train_indices[start:start + chunk_size]

        chunk = np.asarray(
            patch_array[batch_indices],
            dtype=np.float64
        )

        band_sum += chunk.sum(axis=(0, 2, 3))
        band_sq_sum += np.square(chunk).sum(axis=(0, 2, 3))

        pixel_count += (
            chunk.shape[0] * chunk.shape[2] * chunk.shape[3]
        )

    mean = band_sum / pixel_count

    variance = (
        band_sq_sum / pixel_count
    ) - np.square(mean)

    std = np.sqrt(np.maximum(variance, 0))

    std[std < 1e-6] = 1.0

    return mean.astype(np.float32), std.astype(np.float32)


# ============================================================
# 4. DATASET WITH TRAINING-ONLY AUGMENTATION
# ============================================================

class VNIRDataset(Dataset):

    def __init__(
        self,
        patch_array,
        labels,
        indices,
        mean,
        std,
        augment=False
    ):
        self.patches = patch_array
        self.labels = labels
        self.indices = np.asarray(indices)

        self.mean = mean
        self.std = std
        self.augment = augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):

        idx = self.indices[position]

        patch = np.asarray(
            self.patches[idx],
            dtype=np.float32
        ).copy()

        patch = (
            patch - self.mean[:, None, None]
        ) / self.std[:, None, None]

        # Shape: (1, spectral bands, height, width)
        patch = torch.from_numpy(patch).unsqueeze(0)

        if self.augment:

            # Spatial horizontal flip.
            if random.random() < 0.5:
                patch = torch.flip(patch, dims=[-1])

            # Spatial vertical flip.
            if random.random() < 0.5:
                patch = torch.flip(patch, dims=[-2])

            # Rotate by multiples of 90 degrees.
            if random.random() < 0.5:
                k = random.randint(1, 3)
                patch = torch.rot90(
                    patch,
                    k=k,
                    dims=[-2, -1]
                )

            # Small intensity variation.
            if random.random() < 0.5:
                scale = random.uniform(0.95, 1.05)
                patch = patch * scale

            # Small spectral measurement noise.
            if random.random() < 0.5:
                noise = torch.randn_like(patch) * 0.01
                patch = patch + noise

        label = torch.tensor(
            self.labels[idx],
            dtype=torch.long
        )

        return patch, label


# ============================================================
# 5. HYBRID 3D-CNN + VISION TRANSFORMER
#    Preserve spatial information before creating tokens.
# ============================================================

class Hybrid3DCNNViT(nn.Module):

    def __init__(self, num_classes=2):
        super().__init__()

        embedding_dim = 96

        self.cnn = nn.Sequential(

            nn.Conv3d(
                1, 8,
                kernel_size=(7, 3, 3),
                stride=(2, 1, 1),
                padding=(3, 1, 1)
            ),
            nn.BatchNorm3d(8),
            nn.GELU(),

            nn.Conv3d(
                8, 16,
                kernel_size=(5, 3, 3),
                stride=(2, 1, 1),
                padding=(2, 1, 1)
            ),
            nn.BatchNorm3d(16),
            nn.GELU(),

            nn.Conv3d(
                16, 32,
                kernel_size=(3, 3, 3),
                stride=(2, 1, 1),
                padding=1
            ),
            nn.BatchNorm3d(32),
            nn.GELU()
        )

        # Preserve a 3x3 spatial feature map.
        self.pool = nn.AdaptiveAvgPool3d(
            (27, 3, 3)
        )

        # 32 channels * 3 * 3 spatial features.
        self.embedding = nn.Linear(
            32 * 3 * 3,
            embedding_dim
        )

        # 27 spectral tokens + 1 CLS token.
        self.cls_token = nn.Parameter(
            torch.zeros(1, 1, embedding_dim)
        )

        self.position_embedding = nn.Parameter(
            torch.zeros(1, 28, embedding_dim)
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=4,
            dim_feedforward=192,
            dropout=0.15,
            batch_first=True,
            activation="gelu"
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Dropout(0.2),
            nn.Linear(embedding_dim, num_classes)
        )

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(
            self.position_embedding,
            std=0.02
        )

    def forward(self, x):

        # (B, 1, 216, 11, 11)
        features = self.cnn(x)

        # (B, 32, 27, 3, 3)
        features = self.pool(features)

        # (B, 27, 32, 3, 3)
        features = features.permute(0, 2, 1, 3, 4)

        # (B, 27, 288)
        batch_size = features.shape[0]

        features = features.reshape(
            batch_size,
            27,
            32 * 3 * 3
        )

        # (B, 27, 96)
        tokens = self.embedding(features)

        cls = self.cls_token.expand(
            batch_size, -1, -1
        )

        tokens = torch.cat([cls, tokens], dim=1)

        tokens = tokens + self.position_embedding

        transformed = self.transformer(tokens)

        return self.classifier(transformed[:, 0])


# ============================================================
# 6. EVALUATION HELPERS
# ============================================================

def calculate_metrics(y_true, probabilities):

    predictions = (probabilities >= 0.5).astype(int)

    result = {
        "Accuracy": accuracy_score(y_true, predictions),
        "Balanced_Accuracy": balanced_accuracy_score(
            y_true, predictions
        ),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_true, predictions, zero_division=0
        )
    }

    if len(np.unique(y_true)) == 2:
        result["ROC_AUC"] = roc_auc_score(
            y_true, probabilities
        )
    else:
        result["ROC_AUC"] = np.nan

    return result


def aggregate_predictions(predictions):

    # First aggregate patches into physical leaves.
    leaf = (
        predictions.groupby(
            ["Pot", "Sample_ID", "Leaf"],
            as_index=False
        )
        .agg(
            y_true=("y_true", "first"),
            infected_probability=(
                "infected_probability", "mean"
            ),
            Patch_Count=("y_true", "size")
        )
    )

    leaf["y_pred"] = (
        leaf["infected_probability"] >= 0.5
    ).astype(int)

    # Then aggregate leaves into pots.
    # Every leaf receives equal weight.
    pot = (
        leaf.groupby("Pot", as_index=False)
        .agg(
            y_true=("y_true", "first"),
            infected_probability=(
                "infected_probability", "mean"
            ),
            Leaves=("Leaf", "size")
        )
    )

    pot["y_pred"] = (
        pot["infected_probability"] >= 0.5
    ).astype(int)

    return leaf, pot


# ============================================================
# 7. FIVE-FOLD GROUPED TRAINING
# ============================================================

all_fold_metrics = []
all_histories = []
all_oof_predictions = []

labels = index["Disease_Label"].to_numpy(dtype=np.int64)
pots = index["Pot"].to_numpy()

for fold in fold_values:

    print("\n" + "=" * 75)
    print(f"STARTING FOLD {fold}")
    print("=" * 75)

    set_seed(SEED + int(fold))

    test_mask = index["fold"].to_numpy() == fold

    test_indices = np.where(test_mask)[0]
    train_val_indices = np.where(~test_mask)[0]

    test_pots = sorted(
        index.loc[test_mask, "Pot"].unique()
    )

    remaining_pots = sorted(
        index.loc[~test_mask, "Pot"].unique()
    )

    # --------------------------------------------------------
    # Inner grouped validation split.
    # Split the remaining pots, never individual patches.
    # --------------------------------------------------------

    pot_table = (
        index.loc[
            ~test_mask,
            ["Pot", "Disease_Label"]
        ]
        .drop_duplicates("Pot")
        .reset_index(drop=True)
    )

    inner_splitter = StratifiedGroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=SEED + int(fold)
    )

    inner_train_pos, inner_val_pos = next(
        inner_splitter.split(
            pot_table,
            pot_table["Disease_Label"],
            groups=pot_table["Pot"]
        )
    )

    inner_train_pots = set(
        pot_table.iloc[inner_train_pos]["Pot"]
    )

    validation_pots = set(
        pot_table.iloc[inner_val_pos]["Pot"]
    )

    train_indices = np.where(
        index["Pot"].isin(inner_train_pots).to_numpy()
    )[0]

    val_indices = np.where(
        index["Pot"].isin(validation_pots).to_numpy()
    )[0]

    # Safety checks.
    assert set(index.iloc[train_indices]["Pot"]).isdisjoint(
        validation_pots
    )

    assert set(index.iloc[train_indices]["Pot"]).isdisjoint(
        test_pots
    )

    assert validation_pots.isdisjoint(test_pots)

    print(f"Training pots: {len(inner_train_pots)}")
    print(f"Validation pots: {len(validation_pots)}")
    print(f"Test pots: {len(test_pots)}")

    print(
        f"Training patches: {len(train_indices)}, "
        f"Validation patches: {len(val_indices)}, "
        f"Test patches: {len(test_indices)}"
    )

    # --------------------------------------------------------
    # Fold-specific normalization.
    # --------------------------------------------------------

    print("\nCalculating training-only normalization...")

    mean, std = calculate_normalization(
        patches,
        train_indices
    )

    np.savez(
        OUTPUT_DIR / f"fold_{fold}_normalization.npz",
        mean=mean,
        std=std
    )

    # --------------------------------------------------------
    # Datasets and loaders.
    # --------------------------------------------------------

    train_dataset = VNIRDataset(
        patches, labels, train_indices,
        mean, std, augment=True
    )

    val_dataset = VNIRDataset(
        patches, labels, val_indices,
        mean, std, augment=False
    )

    test_dataset = VNIRDataset(
        patches, labels, test_indices,
        mean, std, augment=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    # --------------------------------------------------------
    # Model, loss and optimizer.
    # --------------------------------------------------------

    model = Hybrid3DCNNViT().to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
        min_lr=1e-6
    )

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0

    fold_history = []

    # --------------------------------------------------------
    # Training with early stopping.
    # --------------------------------------------------------

    for epoch in range(EPOCHS):

        model.train()

        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0

        for batch_x, batch_y in train_loader:

            batch_x = batch_x.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            outputs = model(batch_x)

            loss = criterion(outputs, batch_y)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            train_loss_sum += (
                loss.item() * batch_y.size(0)
            )

            predictions = outputs.argmax(dim=1)

            train_correct += (
                predictions == batch_y
            ).sum().item()

            train_total += batch_y.size(0)

        train_loss = train_loss_sum / train_total
        train_accuracy = train_correct / train_total

        # Validation.
        model.eval()

        val_loss_sum = 0.0
        val_total = 0

        val_probabilities = []
        val_labels = []

        with torch.no_grad():

            for batch_x, batch_y in val_loader:

                batch_x = batch_x.to(DEVICE)
                batch_y = batch_y.to(DEVICE)

                outputs = model(batch_x)

                loss = criterion(outputs, batch_y)

                probabilities = torch.softmax(
                    outputs, dim=1
                )[:, 1]

                val_loss_sum += (
                    loss.item() * batch_y.size(0)
                )

                val_total += batch_y.size(0)

                val_probabilities.extend(
                    probabilities.cpu().numpy()
                )

                val_labels.extend(
                    batch_y.cpu().numpy()
                )

        val_loss = val_loss_sum / val_total

        # Validation pot-level loss selection.
        val_frame = index.iloc[val_indices][
            ["Pot", "Sample_ID", "Leaf"]
        ].copy()

        val_frame["y_true"] = np.asarray(val_labels)
        val_frame["infected_probability"] = np.asarray(
            val_probabilities
        )

        _, val_pot_predictions = aggregate_predictions(
            val_frame
        )

        val_pot_loss = nn.functional.binary_cross_entropy(
            torch.tensor(
                val_pot_predictions[
                    "infected_probability"
                ].to_numpy(),
                dtype=torch.float32
            ),
            torch.tensor(
                val_pot_predictions["y_true"].to_numpy(),
                dtype=torch.float32
            )
        ).item()

        scheduler.step(val_pot_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        history_row = {
            "fold": fold,
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_patch_loss": val_loss,
            "validation_pot_loss": val_pot_loss,
            "learning_rate": current_lr
        }

        fold_history.append(history_row)
        all_histories.append(history_row)

        print(
            f"Fold {fold} | Epoch {epoch + 1:02d}/{EPOCHS} "
            f"| Train Loss {train_loss:.4f} "
            f"| Train Acc {train_accuracy:.4f} "
            f"| Val Pot Loss {val_pot_loss:.4f} "
            f"| LR {current_lr:.6f}"
        )

        if val_pot_loss < best_val_loss - 1e-5:

            best_val_loss = val_pot_loss

            best_state = copy.deepcopy({
                key: value.detach().cpu()
                for key, value in model.state_dict().items()
            })

            patience_counter = 0

        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            print("Early stopping triggered.")
            break

    # --------------------------------------------------------
    # Restore best validation checkpoint.
    # --------------------------------------------------------

    if best_state is None:
        raise RuntimeError(
            f"No best checkpoint was saved for fold {fold}"
        )

    model.load_state_dict(best_state)
    model.eval()

    torch.save(
        {
            "model_state_dict": best_state,
            "fold": int(fold),
            "model_name": "Hybrid_3D_CNN_Vision_Transformer",
            "input_shape": [1, 216, 11, 11],
            "embedding_dim": 96,
            "transformer_layers": 2,
            "num_heads": 4,
            "band_mean": mean,
            "band_std": std
        },
        OUTPUT_DIR / f"fold_{fold}_hybrid_model.pth"
    )

    # --------------------------------------------------------
    # Test only on unseen pots.
    # --------------------------------------------------------

    test_probabilities = []

    with torch.no_grad():

        for batch_x, _ in test_loader:

            batch_x = batch_x.to(DEVICE)

            outputs = model(batch_x)

            probabilities = torch.softmax(
                outputs, dim=1
            )[:, 1]

            test_probabilities.extend(
                probabilities.cpu().numpy()
            )

    fold_predictions = index.iloc[test_indices][
        [
            "Patch_ID", "Pot", "Sample_ID", "Leaf",
            "Disease_Label", "fold"
        ]
    ].copy()

    fold_predictions["y_true"] = labels[test_indices]

    fold_predictions["infected_probability"] = np.asarray(
        test_probabilities
    )

    fold_predictions["y_pred"] = (
        fold_predictions["infected_probability"] >= 0.5
    ).astype(int)

    all_oof_predictions.append(fold_predictions)

    # Save fold training history.
    pd.DataFrame(fold_history).to_csv(
        OUTPUT_DIR / f"fold_{fold}_history.csv",
        index=False
    )

    print(f"\nFold {fold} test completed.")

    del model, optimizer, scheduler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# 8. COMBINE OUT-OF-FOLD PREDICTIONS
# ============================================================

print("\n" + "=" * 75)
print("GENERATING FINAL OUT-OF-FOLD RESULTS")
print("=" * 75)

oof = pd.concat(
    all_oof_predictions,
    ignore_index=True
)

oof = oof.sort_values("Patch_ID").reset_index(drop=True)

if len(oof) != len(index):
    raise RuntimeError("OOF predictions do not cover every patch.")

if oof["Patch_ID"].duplicated().any():
    raise RuntimeError("Duplicate OOF predictions detected.")

leaf_predictions, pot_predictions = aggregate_predictions(oof)

patch_metrics = calculate_metrics(
    oof["y_true"].to_numpy(),
    oof["infected_probability"].to_numpy()
)

leaf_metrics = calculate_metrics(
    leaf_predictions["y_true"].to_numpy(),
    leaf_predictions["infected_probability"].to_numpy()
)

pot_metrics = calculate_metrics(
    pot_predictions["y_true"].to_numpy(),
    pot_predictions["infected_probability"].to_numpy()
)

print("\nPATCH-LEVEL METRICS")
for key, value in patch_metrics.items():
    print(f"{key}: {value:.4f}")

print("\nLEAF-LEVEL METRICS")
for key, value in leaf_metrics.items():
    print(f"{key}: {value:.4f}")

print("\nPOT-LEVEL METRICS")
for key, value in pot_metrics.items():
    print(f"{key}: {value:.4f}")

# ------------------------------------------------------------
# Per-fold pot metrics.
# ------------------------------------------------------------

fold_metric_rows = []

for fold in fold_values:

    fold_pots = pot_predictions[
        pot_predictions["Pot"].isin(
            index.loc[index["fold"] == fold, "Pot"].unique()
        )
    ]

    metrics = calculate_metrics(
        fold_pots["y_true"].to_numpy(),
        fold_pots["infected_probability"].to_numpy()
    )

    metrics["fold"] = int(fold)
    metrics["test_pots"] = len(fold_pots)

    fold_metric_rows.append(metrics)

fold_metrics = pd.DataFrame(fold_metric_rows)

# ------------------------------------------------------------
# Save all results.
# ------------------------------------------------------------

oof.to_csv(
    OUTPUT_DIR / "oof_patch_predictions.csv",
    index=False
)

leaf_predictions.to_csv(
    OUTPUT_DIR / "oof_leaf_predictions.csv",
    index=False
)

pot_predictions.to_csv(
    OUTPUT_DIR / "oof_pot_predictions.csv",
    index=False
)

fold_metrics.to_csv(
    OUTPUT_DIR / "fold_metrics.csv",
    index=False
)

pd.DataFrame(all_histories).to_csv(
    OUTPUT_DIR / "training_history.csv",
    index=False
)

overall_metrics = {
    "model": "Hybrid 3D-CNN + Vision Transformer",
    "evaluation": "Five-fold pot-grouped cross-validation",
    "fold_assignments": "Reused from existing 3D-CNN OOF predictions",
    "patch_metrics": patch_metrics,
    "leaf_metrics": leaf_metrics,
    "pot_metrics": pot_metrics,
    "number_of_pots": int(index["Pot"].nunique()),
    "number_of_leaves": int(
        index[["Sample_ID", "Leaf"]].drop_duplicates().shape[0]
    ),
    "number_of_patches": int(len(index)),
    "threshold": 0.5,
    "training_augmentation": True
}

with open(
    OUTPUT_DIR / "overall_metrics.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(overall_metrics, f, indent=4)

print("\n" + "=" * 75)
print("HYBRID 3D-CNN + VIT GROUPED CV COMPLETED")
print("=" * 75)

print(f"\nResults directory: {OUTPUT_DIR}")
print("Saved:")
print("- fold_1_hybrid_model.pth ... fold_5_hybrid_model.pth")
print("- fold-specific normalization files")
print("- fold-specific training histories")
print("- oof_patch_predictions.csv")
print("- oof_leaf_predictions.csv")
print("- oof_pot_predictions.csv")
print("- fold_metrics.csv")
print("- training_history.csv")
print("- overall_metrics.json")

print("\nIMPORTANT:")
print("These are cross-validation results, not training accuracy.")
print("Each pot is held out from model training in its test fold.")
print("The five-fold results are exploratory because earlier")
print("experiments used the same dataset for model exploration.")
