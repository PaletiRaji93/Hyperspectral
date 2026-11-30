
from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PATCH_PATH = PROJECT_ROOT / "outputs" / "3dcnn" / "vnir_patches.npy"
INDEX_PATH = PROJECT_ROOT / "outputs" / "3dcnn" / "vnir_patch_index.csv"

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "final_vnir_hybrid_model"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
EPOCHS = 40
BATCH_SIZE = 8
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 2. LOAD DATA
# ============================================================

set_seed(SEED)

print("=" * 70)
print("TERRASPECTRA - FINAL VNIR HYBRID 3D-CNN + VIT MODEL")
print("=" * 70)

if not PATCH_PATH.exists():
    raise FileNotFoundError(f"Patch dataset not found: {PATCH_PATH}")

if not INDEX_PATH.exists():
    raise FileNotFoundError(f"Patch index not found: {INDEX_PATH}")

patches = np.load(PATCH_PATH, mmap_mode="r")
index = pd.read_csv(INDEX_PATH)

required_columns = ["Disease_Label", "Pot", "Leaf"]

missing = [c for c in required_columns if c not in index.columns]
if missing:
    raise ValueError(f"Missing columns in patch index: {missing}")

if len(patches) != len(index):
    raise ValueError(
        f"Patch/index mismatch: {len(patches)} patches, "
        f"{len(index)} index rows"
    )

if patches.ndim != 4:
    raise ValueError(
        f"Expected patches with shape (N, bands, height, width), "
        f"received {patches.shape}"
    )

if patches.shape[1:] != (216, 11, 11):
    raise ValueError(
        f"Expected patch shape (216, 11, 11), "
        f"received {patches.shape[1:]}"
    )

X = patches
y = index["Disease_Label"].to_numpy(dtype=np.int64)

if not np.isin(y, [0, 1]).all():
    raise ValueError("Disease_Label must contain only 0 and 1.")

print(f"\nPatch shape: {X.shape}")
print(f"Number of patches: {len(X)}")
print(f"Number of pots: {index['Pot'].nunique()}")
print(f"Number of leaves: {index['Leaf'].nunique()}")
print(f"Device: {DEVICE}")

print("\nClass distribution:")
print(pd.Series(y).value_counts().sort_index())


# ============================================================
# 3. CALCULATE PER-BAND NORMALIZATION
#    Use all patches for the final all-data training run.
#    Process in chunks to limit RAM usage.
# ============================================================

print("\nCalculating per-band mean and standard deviation...")

n_patches, n_bands, height, width = X.shape

band_sum = np.zeros(n_bands, dtype=np.float64)
band_squared_sum = np.zeros(n_bands, dtype=np.float64)

chunk_size = 32

for start in range(0, n_patches, chunk_size):
    end = min(start + chunk_size, n_patches)

    chunk = np.asarray(X[start:end], dtype=np.float64)

    band_sum += chunk.sum(axis=(0, 2, 3))
    band_squared_sum += np.square(chunk).sum(axis=(0, 2, 3))

pixel_count = n_patches * height * width

band_mean = band_sum / pixel_count
band_variance = (band_squared_sum / pixel_count) - np.square(band_mean)
band_std = np.sqrt(np.maximum(band_variance, 0))

# Prevent division by zero.
band_std[band_std < 1e-6] = 1.0

print("Normalization statistics calculated.")


# ============================================================
# 4. DATASET
# ============================================================

class VNIRPatchDataset(Dataset):

    def __init__(self, patch_array, labels, mean, std):
        self.patches = patch_array
        self.labels = labels

        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):

        patch = np.asarray(self.patches[idx], dtype=np.float32)

        patch = (
            patch - self.mean[:, None, None]
        ) / self.std[:, None, None]

        # Add channel dimension:
        # (216, 11, 11) -> (1, 216, 11, 11)

        patch = torch.from_numpy(patch).unsqueeze(0)

        label = torch.tensor(
            self.labels[idx],
            dtype=torch.long
        )

        return patch, label


dataset = VNIRPatchDataset(
    X,
    y,
    band_mean,
    band_std
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=False
)


# ============================================================
# 5. HYBRID 3D-CNN + VISION TRANSFORMER
# ============================================================

class Hybrid3DCNNViT(nn.Module):

    def __init__(
        self,
        num_classes=2,
        embedding_dim=64,
        num_heads=4,
        transformer_layers=2
    ):
        super().__init__()

        # 3D-CNN: local spatial-spectral feature extraction.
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

        # Compress spatial dimensions while retaining
        # a sequence of spectral tokens.
        self.spectral_pool = nn.AdaptiveAvgPool3d(
            (32, 1, 1)
        )

        self.embedding = nn.Linear(
            32,
            embedding_dim
        )

        # Learnable classification token.
        self.cls_token = nn.Parameter(
            torch.zeros(1, 1, embedding_dim)
        )

        # 32 spectral tokens + 1 CLS token.
        self.position_embedding = nn.Parameter(
            torch.zeros(1, 33, embedding_dim)
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=128,
            dropout=0.1,
            batch_first=True,
            activation="gelu"
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=transformer_layers
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, num_classes)
        )

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(
            self.position_embedding,
            std=0.02
        )

    def forward(self, x):

        # Input: (B, 1, 216, 11, 11)
        features = self.cnn(x)

        # Output: (B, 32, 32, 1, 1)
        features = self.spectral_pool(features)

        # (B, 32, 32, 1, 1) -> (B, 32, 32)
        features = features.squeeze(-1).squeeze(-1)

        # Spectral tokens: (B, 32, embedding_dim)
        tokens = self.embedding(features)

        batch_size = tokens.shape[0]

        cls_tokens = self.cls_token.expand(
            batch_size, -1, -1
        )

        tokens = torch.cat(
            [cls_tokens, tokens],
            dim=1
        )

        tokens = tokens + self.position_embedding

        # Vision Transformer self-attention.
        transformed = self.transformer(tokens)

        # Classification from CLS token.
        output = self.classifier(
            transformed[:, 0]
        )

        return output


# ============================================================
# 6. INITIALIZE MODEL
# ============================================================

model = Hybrid3DCNNViT().to(DEVICE)

total_parameters = sum(
    p.numel() for p in model.parameters()
)

print(f"\nModel: Hybrid 3D-CNN + ViT")
print(f"Trainable parameters: {total_parameters:,}")


# ============================================================
# 7. TRAINING CONFIGURATION
# ============================================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

history = []


# ============================================================
# 8. TRAIN FINAL MODEL ON ALL PATCHES
# ============================================================

print("\nStarting final model training...")
print(f"Epochs: {EPOCHS}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Learning rate: {LEARNING_RATE}")

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for batch_x, batch_y in loader:

        batch_x = batch_x.to(DEVICE)
        batch_y = batch_y.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(batch_x)

        loss = criterion(outputs, batch_y)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * batch_y.size(0)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        correct += (
            predictions == batch_y
        ).sum().item()

        total += batch_y.size(0)

    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    history.append({
        "Epoch": epoch + 1,
        "Training_Loss": epoch_loss,
        "Training_Accuracy": epoch_accuracy
    })

    print(
        f"Epoch [{epoch + 1:02d}/{EPOCHS}] "
        f"Loss: {epoch_loss:.4f} "
        f"Training Accuracy: {epoch_accuracy:.4f}"
    )


# ============================================================
# 9. SAVE FINAL MODEL AND PREPROCESSING INFORMATION
# ============================================================

checkpoint_path = OUTPUT_DIR / "final_vnir_hybrid_3dcnn_vit.pth"

checkpoint = {
    "model_state_dict": model.cpu().state_dict(),
    "band_mean": band_mean.astype(np.float32),
    "band_std": band_std.astype(np.float32),
    "model_name": "Hybrid_3D_CNN_Vision_Transformer",
    "input_shape": [1, 216, 11, 11],
    "num_classes": 2,
    "class_mapping": {
        "0": "Non-Infected",
        "1": "Infected"
    },
    "embedding_dim": 64,
    "num_heads": 4,
    "transformer_layers": 2,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "random_seed": SEED
}

torch.save(checkpoint, checkpoint_path)

# Save training history.
history_path = OUTPUT_DIR / "training_history.csv"

pd.DataFrame(history).to_csv(
    history_path,
    index=False
)

# Save configuration.
config = {
    "model": "Hybrid 3D-CNN + Vision Transformer",
    "framework": "PyTorch",
    "input_dataset": str(PATCH_PATH),
    "number_of_patches": int(len(X)),
    "number_of_pots": int(index["Pot"].nunique()),
    "number_of_leaves": int(index["Leaf"].nunique()),
    "spectral_bands": 216,
    "patch_size": [11, 11],
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "device": str(DEVICE),
    "trainable_parameters": total_parameters,
    "training_accuracy_is_independent_test": False
}

with open(
    OUTPUT_DIR / "model_config.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(config, f, indent=4)

print("\n" + "=" * 70)
print("FINAL VNIR HYBRID MODEL TRAINING COMPLETED")
print("=" * 70)

print(f"\nModel saved: {checkpoint_path}")
print(f"Training history: {history_path}")
print(f"Configuration: {OUTPUT_DIR / 'model_config.json'}")

print("\nRemember:")
print("Training accuracy is not independent test performance.")
print("Use grouped cross-validation results for model evaluation.")
