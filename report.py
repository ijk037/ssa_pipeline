"""
report.py
Run this after train.py and main.py to generate all graphs and numbers
for your PBL report, working ONLY on real-life datasets.

Outputs (saved to ./report_output/):
    1. training_curve.png       — loss and accuracy over epochs on real dataset
    2. confusion_matrix.png     — CNN classification performance on real patches
    3. tracking_path.png        — satellite path: true vs UKF estimated (ECI coordinates)
    4. velocity_estimate.png    — UKF velocity convergence in ECI (km/s) over frames
    5. report_numbers.txt       — all key numbers, IOD benchmark table, and MCMC scaling metrics
"""

import os
import time
import math
import zipfile
import numpy as np
import torch
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
from torch.utils.data import DataLoader

from train import RealDebrisDataset
from cnn_model import SimpleCNN, detect_candidates
from ukf import SatelliteTracker, hx
from astrometry import AstrometricSolver
from iod import OrbitDeterminator
from data_association import SSMCMCSolver

# ── Setup ─────────────────────────────────────────────────────────────────────

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
OUT_DIR    = os.path.join(BASE_DIR, "report_output")
MODEL_PATH = os.path.join(BASE_DIR, "satellite_cnn.pth")
IMG_SIZE   = 512
os.makedirs(OUT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─────────────────────────────────────────────────────────────────────────────
# 1. RE-RUN TRAINING TO COLLECT LOSS/ACCURACY CURVES
# ─────────────────────────────────────────────────────────────────────────────

print("\n[1/5] Collecting training curves (15 epochs) on real dataset...")

import torch.nn as nn

train_dataset = RealDebrisDataset(num_images=800, is_train=True)
val_dataset = RealDebrisDataset(num_images=800, is_train=False)

indices = list(range(len(train_dataset)))
val_size = int(0.2 * len(train_dataset))
train_idx, val_idx = indices[val_size:], indices[:val_size]

train_ds = torch.utils.data.Subset(train_dataset, train_idx)
val_ds = torch.utils.data.Subset(val_dataset, val_idx)
tl = DataLoader(train_ds, batch_size=32, shuffle=True)
vl = DataLoader(val_ds,   batch_size=32, shuffle=False)

curve_model = SimpleCNN().to(device)
opt         = torch.optim.Adam(curve_model.parameters(), lr=1e-3, weight_decay=1e-4)
crit        = nn.CrossEntropyLoss()

train_losses, val_losses, train_accs, val_accs = [], [], [], []

for epoch in range(1, 16):
    curve_model.train()
    tl_, tc, tt = 0.0, 0, 0
    for imgs, labs in tl:
        imgs, labs = imgs.to(device), labs.to(device)
        opt.zero_grad()
        out  = curve_model(imgs)
        loss = crit(out, labs)
        loss.backward(); opt.step()
        tl_ += loss.item() * imgs.size(0)
        tc  += (out.argmax(1) == labs).sum().item()
        tt  += imgs.size(0)

    curve_model.eval()
    vl_, vc, vt = 0.0, 0, 0
    with torch.no_grad():
        for imgs, labs in vl:
            imgs, labs = imgs.to(device), labs.to(device)
            out  = curve_model(imgs)
            loss = crit(out, labs)
            vl_ += loss.item() * imgs.size(0)
            vc  += (out.argmax(1) == labs).sum().item()
            vt  += imgs.size(0)

    train_losses.append(tl_ / tt)
    val_losses.append(vl_ / vt)
    train_accs.append(100 * tc / tt)
    val_accs.append(100 * vc / vt)
    print(f"  Epoch {epoch:>2}/15  train acc: {train_accs[-1]:.1f}%  val acc: {val_accs[-1]:.1f}%")

# Save model weights to path
torch.save(curve_model.state_dict(), MODEL_PATH)

# Plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
epochs = range(1, 16)

ax1.plot(epochs, train_losses, 'o-', color='steelblue',  label='Train loss')
ax1.plot(epochs, val_losses,   's-', color='darkorange', label='Val loss')
ax1.set_xlabel('Epoch'); ax1.set_ylabel('Cross-entropy loss')
ax1.set_title('Training & Validation Loss'); ax1.legend(); ax1.grid(alpha=0.3)

ax2.plot(epochs, train_accs, 'o-', color='steelblue',  label='Train acc')
ax2.plot(epochs, val_accs,   's-', color='darkorange', label='Val acc')
ax2.set_ylim(0, 105)
ax2.set_xlabel('Epoch'); ax2.set_ylabel('Accuracy (%)')
ax2.set_title('Training & Validation Accuracy'); ax2.legend(); ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "training_curve.png"), dpi=150)
plt.close()
print("  Saved training_curve.png")


# ─────────────────────────────────────────────────────────────────────────────
# 2. CONFUSION MATRIX
# ─────────────────────────────────────────────────────────────────────────────

print("\n[2/5] Building confusion matrix on real patch dataset...")

y_true, y_pred = [], []
curve_model.eval()
with torch.no_grad():
    for imgs, labs in vl:
        imgs = imgs.to(device)
        out = curve_model(imgs)
        preds = out.argmax(1).cpu().numpy()
        y_true.extend(labs.numpy())
        y_pred.extend(preds)

cm = confusion_matrix(y_true, y_pred)
report_str = classification_report(y_true, y_pred, target_names=["Background", "Debris"])
print(report_str)

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=["Background", "Debris"],
            yticklabels=["Background", "Debris"], ax=ax)
ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
ax.set_title('CNN Patch Confusion Matrix')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "confusion_matrix.png"), dpi=150)
plt.close()
print("  Saved confusion_matrix.png")


# ─────────────────────────────────────────────────────────────────────────────
# 3. 6-DOF ORBITAL TRACKING PATH (ECI Coordinate Plot from real frames)
# ─────────────────────────────────────────────────────────────────────────────

print("\n[3/5] Running 6-DOF tracking simulation on real test frames...")

ZIP_PATH = os.path.join(BASE_DIR, "datasets", "archive.zip")
z = zipfile.ZipFile(ZIP_PATH)

station_pos = np.array([6378.137, 0.0, 0.0])
tracker = SatelliteTracker(dt=1.0, process_noise_std=0.005, measurement_noise_std=0.0005, station_pos=station_pos)
solver = AstrometricSolver(image_size=IMG_SIZE)

est_positions  = []
detected_frames = []
total_frames = 15

for i in range(total_frames):
    img_data = z.read(f"debris-detection/test/{i}.jpg")
    img = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_GRAYSCALE)

    candidates = detect_candidates(img)
    verified_centroids = []

    for cy, cx in candidates:
        if 32 <= cy < 480 and 32 <= cx < 480:
            patch = img[cy-32:cy+32, cx-32:cx+32]
            patch_norm = patch.astype(np.float32) / 255.0
            
            tensor = torch.tensor(patch_norm).unsqueeze(0).unsqueeze(0).to(device)
            with torch.no_grad():
                logits = curve_model(tensor)
                prob = torch.softmax(logits, dim=1)[0][1].item()
            
            if prob >= 0.5:
                verified_centroids.append((cy, cx, prob))

    radec_obs = None
    if len(verified_centroids) > 0:
        best_debris = max(verified_centroids, key=lambda x: x[2])
        cy, cx, prob = best_debris
        ra, dec = solver.pixel_to_radec(cx, cy)
        radec_obs = np.array([ra, dec])
        detected_frames.append(i)

    state = tracker.update(radec_obs)
    
    if state is not None:
        est_positions.append(state[0:3])
    else:
        est_positions.append(np.array([np.nan, np.nan, np.nan]))

est_positions  = np.array(est_positions)

# Plot ECI Position tracking
fig, ax = plt.subplots(figsize=(7, 7))
valid_mask = ~np.isnan(est_positions[:, 0])
if np.any(valid_mask):
    ax.plot(est_positions[valid_mask, 0], est_positions[valid_mask, 1], 's--', color='darkorange', label='UKF 6-DOF estimate', linewidth=2, markersize=4)
ax.set_xlabel('ECI X position (km)'); ax.set_ylabel('ECI Y position (km)')
ax.set_title('Debris 6-DOF Path: UKF Estimate (ECI)')
ax.legend(); ax.grid(alpha=0.3)
ax.set_aspect('equal')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "tracking_path.png"), dpi=150)
plt.close()
print("  Saved tracking_path.png")


# ─────────────────────────────────────────────────────────────────────────────
# 4. VELOCITY CONVERGENCE
# ─────────────────────────────────────────────────────────────────────────────

print("\n[4/5] Plotting 6-DOF velocity convergence...")

tracker2 = SatelliteTracker(dt=1.0, process_noise_std=0.005, measurement_noise_std=0.0005, station_pos=station_pos)
est_velocities = []

for i in range(total_frames):
    img_data = z.read(f"debris-detection/test/{i}.jpg")
    img = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_GRAYSCALE)

    candidates = detect_candidates(img)
    verified_centroids = []

    for cy, cx in candidates:
        if 32 <= cy < 480 and 32 <= cx < 480:
            patch = img[cy-32:cy+32, cx-32:cx+32]
            patch_norm = patch.astype(np.float32) / 255.0
            
            tensor = torch.tensor(patch_norm).unsqueeze(0).unsqueeze(0).to(device)
            with torch.no_grad():
                logits = curve_model(tensor)
                prob = torch.softmax(logits, dim=1)[0][1].item()
            
            if prob >= 0.5:
                verified_centroids.append((cy, cx, prob))

    radec_obs = None
    if len(verified_centroids) > 0:
        best_debris = max(verified_centroids, key=lambda x: x[2])
        cy, cx, prob = best_debris
        ra, dec = solver.pixel_to_radec(cx, cy)
        radec_obs = np.array([ra, dec])

    state = tracker2.update(radec_obs)
    if state is not None:
        est_velocities.append(state[3:6])
    else:
        est_velocities.append(np.array([np.nan, np.nan, np.nan]))

est_velocities = np.array(est_velocities)
frame_idx = list(range(len(est_velocities)))

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(frame_idx, est_velocities[:, 0], 'o-', color='steelblue', label='Vx estimated', markersize=4)
ax.plot(frame_idx, est_velocities[:, 1], 's-', color='darkorange', label='Vy estimated', markersize=4)
ax.plot(frame_idx, est_velocities[:, 2], 'd-', color='forestgreen', label='Vz estimated', markersize=4)

ax.set_xlabel('Frame'); ax.set_ylabel('Velocity (km/s)')
ax.set_title('UKF 6-DOF Velocity Estimate Convergence on Real Data')
ax.legend(ncol=3); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "velocity_estimate.png"), dpi=150)
plt.close()
print("  Saved velocity_estimate.png")


# ─────────────────────────────────────────────────────────────────────────────
# 5. GENERATE IOD BENCHMARK TABLE & DATA ASSOCIATION METRICS
# ─────────────────────────────────────────────────────────────────────────────

print("\n[5/5] Generating IOD comparative benchmark tables & saving report text...")

# Run Orbit Determination Comparison on real TLE files
tle_files = {
    "AMAZONAS-2 (NORAD 35942, GEO)": os.path.join(BASE_DIR, "datasets", "tle.txt"),
    "COSMOS 2356 (NORAD 25946, LEO)": os.path.join(BASE_DIR, "datasets", "tle2.txt"),
    "Starlink 1258 (NORAD 45183, LEO)": os.path.join(BASE_DIR, "datasets", "tle3.txt")
}

iod_table_str = ""

for name, path in tle_files.items():
    if os.path.exists(path):
        iod_table_str += f"\n### IOD Benchmark on {name}\n"
        iod_table_str += """| Gap Length | Algorithm | Semi-Major Axis Err (km) | Eccentricity Err | Inclination Err (deg) | RAAN Err (deg) |
|------------|-----------|--------------------------|------------------|-----------------------|----------------|
"""
        try:
            determinator = OrbitDeterminator.from_tle(path)
            iod_results = determinator.benchmark_all_methods()
            for gap in sorted(iod_results.keys()):
                gap_min = int(gap / 60)
                gap_label = f"{gap_min} min"
                for method in ["Laplace", "Gauss", "Circularised Gauss", "Gooding"]:
                    metrics = iod_results[gap][method]
                    iod_table_str += f"| {gap_label:<10} | {method:<19} | {metrics['err_a_km']:24.2f} | {metrics['err_e']:16.7f} | {metrics['err_i_deg']:21.5f} | {metrics['err_o_deg']:14.5f} |\n"
        except Exception as e:
            iod_table_str += f"Error benchmarking TLE {name}: {e}\n"

# Run MCMC Data Association Speed test
mcmc_solver = SSMCMCSolver()
mcmc_scalability_str = ""

for size in [5, 10, 20, 50]:
    tracks = list(range(size))
    observations = np.random.rand(size, 2) * 256.0
    track_preds = np.random.rand(size, 2) * 256.0
    covariances = np.array([np.eye(2) * 4.0 for _ in range(size)])

    t0 = time.perf_counter()
    mcmc_solver.solve_association(tracks, observations, track_preds, covariances, num_samples=150, burn_in=30)
    t_duration = time.perf_counter() - t0

    if size <= 10:
        combinatorial_states = f"{math.factorial(size):,}"
    else:
        combinatorial_states = f"O(10^{int(size * np.log10(size) - size * np.log10(np.e))})"

    mcmc_scalability_str += f"  - Targets/Obs: {size:<3} | Traditional Combinations: {combinatorial_states:<10} | SSMCMC Execution Time: {t_duration*1000:6.2f} ms\n"

tn, fp, fn, tp = cm.ravel()
precision  = tp / (tp + fp) if (tp + fp) > 0 else 0
recall     = tp / (tp + fn) if (tp + fn) > 0 else 0
f1         = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
accuracy   = (tp + tn) / (tp + tn + fp + fn)

summary = f"""=================================================
  SPACE SITUATIONAL AWARENESS (SSA) RESULTS
=================================================

CNN SATELLITE DETECTION (Real Validation Patches)
  Accuracy  : {accuracy*100:.2f}%
  Precision : {precision*100:.2f}%
  Recall    : {recall*100:.2f}%
  F1 Score  : {f1*100:.2f}%

  Confusion matrix:
    True Negatives  (background): {tn}
    False Positives (false alarm): {fp}
    False Negatives (missed)    : {fn}
    True Positives  (debris)    : {tp}

6-DOF UKF POSITION ORBIT TRACKING (ECI Coordinates)
  Detections          : {len(detected_frames)} / {total_frames} test frames
  Final UKF velocity  : estimated at [{est_velocities[-1][0]:.3f}, {est_velocities[-1][1]:.3f}, {est_velocities[-1][2]:.3f}] km/s

=================================================
INITIAL ORBIT DETERMINATION (IOD) ACCURACY
================================================={iod_table_str}
=================================================
DATA ASSOCIATION SCALABILITY (SSMCMC PERFORMANCE)
=================================================
{mcmc_scalability_str}
=================================================
"""

print(summary)
with open(os.path.join(OUT_DIR, "report_numbers.txt"), "w") as f:
    f.write(summary)
print("Saved report_numbers.txt")
print(f"\nAll outputs successfully saved to: ./{OUT_DIR}/")
