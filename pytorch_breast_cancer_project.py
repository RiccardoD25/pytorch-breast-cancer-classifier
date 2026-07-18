"""PyTorch binary-classification project using the Wisconsin Breast Cancer dataset.

The script covers data inspection, preprocessing, custom Dataset/DataLoader use,
model training, early stopping, hyperparameter tuning, and final test evaluation.
Run: python pytorch_breast_cancer_project.py
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset


SEED = 42
OUTPUT_DIR = Path(__file__).resolve().parent / "project_outputs"


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TumorDataset(Dataset):
    """Converts NumPy feature and target arrays to float32 tensors."""

    def __init__(self, features: np.ndarray, targets: np.ndarray) -> None:
        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32).reshape(-1, 1)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[index], self.targets[index]


class TumorClassifier(nn.Module):
    """Small multilayer perceptron for tabular binary classification."""

    def __init__(self, input_size: int, hidden_size: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


@dataclass(frozen=True)
class Configuration:
    hidden_size: int
    learning_rate: float
    batch_size: int
    dropout: float


def load_and_split_data() -> dict:
    dataset = load_breast_cancer(as_frame=True)
    features = dataset.data.copy()
    # Original sklearn target: 0=malignant, 1=benign. Remap so malignant=1.
    targets = (1 - dataset.target).astype(np.float32)

    missing_values = int(features.isna().sum().sum())
    duplicate_rows = int(features.duplicated().sum())
    q1, q3 = features.quantile(0.25), features.quantile(0.75)
    iqr = q3 - q1
    outlier_rows = int(((features < q1 - 1.5 * iqr) | (features > q3 + 1.5 * iqr)).any(axis=1).sum())

    # 70% train, 15% validation, 15% test; stratification preserves class balance.
    x_train, x_temp, y_train, y_temp = train_test_split(
        features, targets, test_size=0.30, random_state=SEED, stratify=targets
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
    )

    # Fit only on training data to avoid information leakage.
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_val_scaled = scaler.transform(x_val)
    x_test_scaled = scaler.transform(x_test)

    return {
        "x_train": x_train_scaled,
        "x_val": x_val_scaled,
        "x_test": x_test_scaled,
        "y_train": y_train.to_numpy(),
        "y_val": y_val.to_numpy(),
        "y_test": y_test.to_numpy(),
        "feature_names": list(features.columns),
        "quality": {
            "samples": len(features),
            "features": features.shape[1],
            "missing_values": missing_values,
            "duplicate_rows": duplicate_rows,
            "iqr_flagged_rows": outlier_rows,
            "outlier_decision": "Retained: extreme clinical measurements may be valid observations.",
            "malignant": int(targets.sum()),
            "benign": int((targets == 0).sum()),
            "train_samples": len(x_train),
            "validation_samples": len(x_val),
            "test_samples": len(x_test),
        },
    }


def make_loader(features, targets, batch_size: int, shuffle: bool) -> DataLoader:
    generator = torch.Generator().manual_seed(SEED)
    return DataLoader(
        TumorDataset(features, targets),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
    )


def evaluate_loss(model: nn.Module, loader: DataLoader, loss_fn: nn.Module, device: str) -> float:
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for features, targets in loader:
            features, targets = features.to(device), targets.to(device)
            total_loss += loss_fn(model(features), targets).item() * len(targets)
    return total_loss / len(loader.dataset)


def train_configuration(data: dict, config: Configuration, device: str, max_epochs: int = 200):
    set_seed()
    train_loader = make_loader(data["x_train"], data["y_train"], config.batch_size, True)
    val_loader = make_loader(data["x_val"], data["y_val"], config.batch_size, False)
    model = TumorClassifier(len(data["feature_names"]), config.hidden_size, config.dropout).to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)

    history = {"train_loss": [], "validation_loss": []}
    best_loss, best_state, epochs_without_improvement = float("inf"), None, 0
    patience = 20

    for _epoch in range(max_epochs):
        model.train()
        running_loss = 0.0
        for features, targets in train_loader:
            features, targets = features.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(features), targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(targets)

        train_loss = running_loss / len(train_loader.dataset)
        val_loss = evaluate_loss(model, val_loader, loss_fn, device)
        history["train_loss"].append(train_loss)
        history["validation_loss"].append(val_loss)

        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    model.load_state_dict(best_state)
    model.to(device)
    return model, history, best_loss


def predict(model: nn.Module, loader: DataLoader, device: str) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probabilities, labels = [], []
    with torch.no_grad():
        for features, targets in loader:
            logits = model(features.to(device))
            probabilities.extend(torch.sigmoid(logits).cpu().numpy().ravel())
            labels.extend(targets.numpy().ravel())
    return np.asarray(labels, dtype=int), np.asarray(probabilities)


def save_visuals(history: dict, matrix: np.ndarray) -> None:
    plt.figure(figsize=(7.2, 4.3))
    plt.plot(history["train_loss"], label="Training loss", linewidth=2)
    plt.plot(history["validation_loss"], label="Validation loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Binary cross-entropy loss")
    plt.title("Training converged without sustained overfitting")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "learning_curve.png", dpi=180)
    plt.close()

    plt.figure(figsize=(4.8, 4.2))
    plt.imshow(matrix, cmap="Blues")
    plt.title("Test confusion matrix")
    plt.xticks([0, 1], ["Benign", "Malignant"])
    plt.yticks([0, 1], ["Benign", "Malignant"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    for row in range(2):
        for col in range(2):
            plt.text(col, row, matrix[row, col], ha="center", va="center", fontsize=16)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=180)
    plt.close()


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    set_seed()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_and_split_data()

    configurations = [
        Configuration(32, 0.001, 16, 0.10),
        Configuration(32, 0.001, 32, 0.20),
        Configuration(64, 0.001, 32, 0.20),
        Configuration(64, 0.0005, 32, 0.30),
    ]
    tuning_results = []
    trained_models = []
    for config in configurations:
        model, history, validation_loss = train_configuration(data, config, device)
        tuning_results.append({**asdict(config), "validation_loss": validation_loss, "epochs": len(history["train_loss"])})
        trained_models.append((model, history))

    best_index = int(np.argmin([item["validation_loss"] for item in tuning_results]))
    best_config = configurations[best_index]
    best_model, best_history = trained_models[best_index]

    test_loader = make_loader(data["x_test"], data["y_test"], best_config.batch_size, False)
    y_true, probabilities = predict(best_model, test_loader, device)
    predictions = (probabilities >= 0.50).astype(int)
    matrix = confusion_matrix(y_true, predictions)
    metrics = {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1_score": f1_score(y_true, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "confusion_matrix": matrix.tolist(),
    }

    save_visuals(best_history, matrix)
    report = {
        "device": device,
        "data_quality": data["quality"],
        "tuning_results": tuning_results,
        "best_configuration": asdict(best_config),
        "test_metrics": metrics,
        "classification_report": classification_report(y_true, predictions, target_names=["benign", "malignant"], output_dict=True),
    }
    with open(OUTPUT_DIR / "results.json", "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print(json.dumps(report, indent=2))
    print(f"\nOutputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
