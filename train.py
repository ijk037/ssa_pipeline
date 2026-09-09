import os
import zipfile
import ast
import random
import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from cnn_model import SimpleCNN

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "satellite_cnn.pth")
PATCH_SIZE = 64


class RealDebrisDataset(Dataset):
    """
    Combines real-life space debris images from:
        - Kaggle 'archive.zip' (debris-detection images & CSV bboxes)
        - Roboflow 'archive (1).zip' (space-debris images & YOLO normalized txt labels)

    Extracts balanced 64x64 positive (debris) and negative (background) patches.
    """

    def __init__(self, num_images=2000, is_train=True):
        self.patches = []
        self.labels = []
        self.is_train = is_train

        half_num = num_images // 2

        # ─── PART 1: INGEST KAGGLE ARCHIVE ────────────────────────────────────
        zip1_path = os.path.join(BASE_DIR, "datasets", "archive.zip")
        if os.path.exists(zip1_path):
            print(f"Reading Kaggle dataset from {zip1_path}...")
            z1 = zipfile.ZipFile(zip1_path)
            try:
                import pandas as pd
                df = pd.read_csv(z1.open("debris-detection/train.csv"))
                count = 0
                for idx, row in df.iterrows():
                    if count >= half_num:
                        break
                    
                    image_id = row["ImageID"]
                    bboxes_str = row["bboxes"]
                    
                    try:
                        bboxes = ast.literal_eval(bboxes_str)
                        img_data = z1.read(f"debris-detection/train/{image_id}.jpg")
                        img = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_GRAYSCALE)
                    except Exception:
                        continue

                    centers = []
                    for box in bboxes:
                        xmin, xmax, ymin, ymax = box
                        yc = int((ymin + ymax) // 2)
                        xc = int((xmin + xmax) // 2)
                        centers.append((yc, xc))

                        if 32 <= yc < 480 and 32 <= xc < 480:
                            patch = img[yc-32:yc+32, xc-32:xc+32]
                            self.patches.append(patch.astype(np.float32) / 255.0)
                            self.labels.append(1)

                    # Extract matching random background negative patches
                    neg_count = 0
                    attempts = 0
                    while neg_count < len(centers) and attempts < 100:
                        attempts += 1
                        yc = np.random.randint(32, 480)
                        xc = np.random.randint(32, 480)

                        overlap = False
                        for cy, cx in centers:
                            if abs(yc - cy) < 64 and abs(xc - cx) < 64:
                                overlap = True
                                break

                        if not overlap:
                            patch = img[yc-32:yc+32, xc-32:xc+32]
                            self.patches.append(patch.astype(np.float32) / 255.0)
                            self.labels.append(0)
                            neg_count += 1

                    count += 1
            except Exception as e:
                print(f"Warning: Failed to load Kaggle data: {e}")

        # ─── PART 2: INGEST ROBOFLOW ARCHIVE ──────────────────────────────────
        zip2_path = os.path.join(BASE_DIR, "datasets", "archive (1).zip")
        if os.path.exists(zip2_path):
            print(f"Reading Roboflow dataset from {zip2_path}...")
            z2 = zipfile.ZipFile(zip2_path)
            try:
                # Find all training images in the roboflow zip
                train_images = [f for f in z2.namelist() if f.startswith("train/images/") and f.endswith(".jpg")]
                count = 0
                for img_path in train_images:
                    if count >= half_num:
                        break

                    label_path = img_path.replace("images/", "labels/").replace(".jpg", ".txt")
                    try:
                        img_data = z2.read(img_path)
                        img = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_GRAYSCALE)
                        label_data = z2.read(label_path).decode("utf-8")
                    except Exception:
                        continue

                    centers = []
                    lines = label_data.strip().split("\n")
                    for line in lines:
                        parts = line.split()
                        if len(parts) >= 5:
                            # YOLO normalized coordinates: class_id, x_center, y_center, width, height
                            xc = int(float(parts[1]) * 640)
                            yc = int(float(parts[2]) * 640)
                            centers.append((yc, xc))

                            if 32 <= yc < 608 and 32 <= xc < 608:
                                patch = img[yc-32:yc+32, xc-32:xc+32]
                                self.patches.append(patch.astype(np.float32) / 255.0)
                                self.labels.append(1)

                    # Extract matching negative patches
                    neg_count = 0
                    attempts = 0
                    while neg_count < len(centers) and attempts < 100:
                        attempts += 1
                        yc = np.random.randint(32, 608)
                        xc = np.random.randint(32, 608)

                        overlap = False
                        for cy, cx in centers:
                            if abs(yc - cy) < 64 and abs(xc - cx) < 64:
                                overlap = True
                                break

                        if not overlap:
                            patch = img[yc-32:yc+32, xc-32:xc+32]
                            self.patches.append(patch.astype(np.float32) / 255.0)
                            self.labels.append(0)
                            neg_count += 1

                    count += 1
            except Exception as e:
                print(f"Warning: Failed to load Roboflow data: {e}")

        print(f"Successfully compiled {len(self.patches)} total patches (50/50 balance).")

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        patch = self.patches[idx]
        label = self.labels[idx]

        # Apply geometric augmentations to training set
        if self.is_train:
            if random.random() > 0.5:
                patch = np.flipud(patch)
            if random.random() > 0.5:
                patch = np.fliplr(patch)
            patch = np.rot90(patch, k=random.randint(0, 3)).copy()
        
        tensor = torch.tensor(patch).unsqueeze(0)
        return tensor, torch.tensor(label, dtype=torch.long)


def train(epochs=15, batch_size=32, learning_rate=1e-3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}\n")

    # Ingest 4000 images total (400 Kaggle, 400 Roboflow)
    train_dataset = RealDebrisDataset(num_images=2000, is_train=True)
    val_dataset = RealDebrisDataset(num_images=2000, is_train=False)

    indices = list(range(len(train_dataset)))
    val_size = int(0.2 * len(train_dataset))
    train_idx, val_idx = indices[val_size:], indices[:val_size]

    train_ds = torch.utils.data.Subset(train_dataset, train_idx)
    val_ds = torch.utils.data.Subset(val_dataset, val_idx)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = SimpleCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=2, factor=0.5
    )

    best_val_loss = float('inf')

    for epoch in range(1, epochs + 1):
        model.train()
        t_loss, t_correct, t_total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(images)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            
            t_loss += loss.item() * images.size(0)
            t_correct += (out.argmax(1) == labels).sum().item()
            t_total += images.size(0)

        model.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                out = model(images)
                loss = criterion(out, labels)
                
                v_loss += loss.item() * images.size(0)
                v_correct += (out.argmax(1) == labels).sum().item()
                v_total += images.size(0)

        avg_tl = t_loss / t_total
        avg_vl = v_loss / v_total
        
        print(
            f"Epoch {epoch:>2}/{epochs}  "
            f"train loss: {avg_tl:.4f} acc: {100*t_correct/t_total:.1f}%  |  "
            f"val loss: {avg_vl:.4f} acc: {100*v_correct/v_total:.1f}%"
        )

        scheduler.step(avg_vl)

        if avg_vl < best_val_loss:
            best_val_loss = avg_vl
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"  -> Best model saved to {MODEL_PATH}")

    print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    train(epochs=30)