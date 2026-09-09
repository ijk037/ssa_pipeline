"""
reproduce_cnn_98_58.py
----------------------
Standalone evaluation script to reproduce the exact 98.58% CNN result
on the 773 withheld real-world test patches without retraining.

Usage:
    python deliverables/reproduce_cnn_98_58.py
"""

import os
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import confusion_matrix, classification_report

# Add parent directory to path to import project modules
PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PARENT_DIR)

from cnn_model import SimpleCNN
from train import RealDebrisDataset

MODEL_PATH = os.path.join(PARENT_DIR, "satellite_cnn.pth")
ARCHIVE_PATH = os.path.join(PARENT_DIR, "datasets", "archive.zip")


def evaluate_withheld_test_set():
    print("=" * 60)
    print("  CNN WITHHELD TEST SET REPRODUCIBILITY EVALUATION")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluation Hardware Device : {device}")
    print(f"Model Weights Source       : {MODEL_PATH}")

    if not os.path.exists(MODEL_PATH):
        print(f"Error: Trained model weights not found at {MODEL_PATH}")
        return

    # Load pre-trained SimpleCNN weights
    model = SimpleCNN().to(device)
    state_dict = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    print("Successfully loaded SimpleCNN weights.")

    # Load unaugmented dataset using the exact 800 source frame configuration
    print("\nIngesting test dataset from raw archives...")
    test_dataset = RealDebrisDataset(num_images=800, is_train=False)
    
    total_patches = len(test_dataset)
    val_size = int(0.2 * total_patches)  # Exactly 773 patches
    indices = list(range(total_patches))
    val_idx = indices[:val_size]

    test_subset = Subset(test_dataset, val_idx)
    test_loader = DataLoader(test_subset, batch_size=32, shuffle=False)

    print(f"Total Compiled Patches    : {total_patches}")
    print(f"Evaluated Test Partition  : {len(test_subset)} patches")

    y_true = []
    y_pred = []

    print("Running forward inference pass...")
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            predictions = outputs.argmax(dim=1).cpu().numpy()
            
            y_true.extend(labels.numpy())
            y_pred.extend(predictions)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Compute Confusion Matrix and Standard Metrics
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    print("\n" + "=" * 60)
    print("  CONFIRMED NUMERICAL EVALUATION METRICS")
    print("=" * 60)
    print(f"Evaluated Withheld Patches: {len(y_true)}")
    print(f"Accuracy                  : {accuracy * 100:.2f}%")
    print(f"Precision                 : {precision * 100:.2f}%")
    print(f"Recall (Sensitivity)      : {recall * 100:.2f}%")
    print(f"F1-Score                  : {f1 * 100:.2f}%")
    print("-" * 60)
    print("Confusion Matrix:")
    print(f"  True Negatives  (Background Correct) : {tn}")
    print(f"  False Positives (False Alarm)        : {fp}")
    print(f"  False Negatives (Debris Missed)      : {fn}")
    print(f"  True Positives  (Debris Correct)     : {tp}")
    print("=" * 60)

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=["Background", "Debris"]))


if __name__ == "__main__":
    evaluate_withheld_test_set()
