import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

np.random.seed(42)
torch.manual_seed(42)

DATA_DIR = "output_static_v6"
MODEL_DIR = os.path.join(DATA_DIR, "model")
os.makedirs(MODEL_DIR, exist_ok=True)

BATCH_SIZE = 128
EPOCHS = 150
LR = 1e-3
PATIENCE = 20
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class SignDataset(Dataset):
    def __init__(self, X, y, augment=False):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = self.X[idx]
        if self.augment:
            x = x + torch.randn_like(x) * 0.05
        return x, self.y[idx]


class SignMLP(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(158, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.4),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def train():
    X = np.load(os.path.join(DATA_DIR, "X.npy"))
    y = np.load(os.path.join(DATA_DIR, "y.npy"))

    with open(os.path.join(DATA_DIR, "labels.json")) as f:
        labels = json.load(f)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-6

    np.save(os.path.join(DATA_DIR, "mean.npy"), mean)
    np.save(os.path.join(DATA_DIR, "std.npy"), std)

    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std

    train_loader = DataLoader(
        SignDataset(X_train, y_train, True),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    val_loader = DataLoader(
        SignDataset(X_val, y_val),
        batch_size=BATCH_SIZE,
    )

    model = SignMLP(len(labels)).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=5
    )

    best_loss = float("inf")
    patience_counter = 0

    for epoch in range(EPOCHS):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        val_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                logits = model(xb)
                loss = criterion(logits, yb)
                val_loss += loss.item()
                preds = logits.argmax(1)
                correct += (preds == yb).sum().item()
                total += yb.size(0)

        val_loss /= len(val_loader)
        acc = correct / total * 100
        scheduler.step(val_loss)

        print(f"Epoch {epoch+1} | Val Loss {val_loss:.4f} | Acc {acc:.2f}%")

        if val_loss < best_loss:
            best_loss = val_loss
            patience_counter = 0
            torch.save(
                model.state_dict(),
                os.path.join(MODEL_DIR, "best_model.pt"),
            )
            print("Saved best model")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print("Early stopping")
                break


if __name__ == "__main__":
    train()