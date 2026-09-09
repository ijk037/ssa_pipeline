import os
import zipfile
import numpy as np
import cv2
import torch

from cnn_model import SimpleCNN, detect_candidates
from astrometry import AstrometricSolver
from ukf import SatelliteTracker


# ── Configuration ─────────────────────────────────────────────────────────────

BASE_DIR          = os.path.dirname(os.path.abspath(__file__))
ZIP_PATH          = os.path.join(BASE_DIR, "datasets", "archive.zip")
MODEL_PATH        = os.path.join(BASE_DIR, "satellite_cnn.pth")
IMG_SIZE          = 512
PATCH_SIZE        = 64


# ── Load trained model ────────────────────────────────────────────────────────

def load_model(path, device):
    model = SimpleCNN().to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    print(f"Loaded model from {path}")
    return model


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run_pipeline(z, model, device, total_frames=20):
    """
    Process a list of test frames from archive.zip end-to-end:
        load -> candidate detection -> patch extraction -> CNN verification -> WCS solve -> 6-DOF UKF
    """
    station_pos = np.array([6378.137, 0.0, 0.0])
    tracker = SatelliteTracker(
        dt=1.0,
        process_noise_std=0.005,
        measurement_noise_std=0.0005,
        station_pos=station_pos
    )
    solver = AstrometricSolver(image_size=IMG_SIZE)
    track = []

    for i in range(total_frames):
        try:
            # Read single test frame directly from zip
            img_data = z.read(f"debris-detection/test/{i}.jpg")
            img = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_GRAYSCALE)

            # Step 1: Detect candidate centroids
            candidates = detect_candidates(img)

            verified_centroids = []

            # Step 2: Extract patches and verify via CNN
            for cy, cx in candidates:
                if 32 <= cy < 480 and 32 <= cx < 480:
                    patch = img[cy-32:cy+32, cx-32:cx+32]
                    patch_norm = patch.astype(np.float32) / 255.0

                    tensor = torch.tensor(patch_norm).unsqueeze(0).unsqueeze(0).to(device)
                    with torch.no_grad():
                        logits = model(tensor)
                        prob = torch.softmax(logits, dim=1)[0][1].item()

                    if prob >= 0.5:
                        verified_centroids.append((cy, cx, prob))

            # Step 3: Astrometric Plate-Solving on best detection
            radec_obs = None
            if len(verified_centroids) > 0:
                best_debris = max(verified_centroids, key=lambda x: x[2])
                cy, cx, prob = best_debris
                ra, dec = solver.pixel_to_radec(cx, cy)
                radec_obs = np.array([ra, dec])

            # Step 4: 6-DOF UKF propagation
            state = tracker.update(radec_obs)

            result = {
                "frame_idx":  i,
                "detected":   radec_obs is not None,
                "centroid":   [float(cx), float(cy)] if radec_obs is not None else None,
                "radec":      radec_obs.tolist() if radec_obs is not None else None,
                "state":      state.tolist() if state is not None else None,
            }
            track.append(result)

            # Console output
            if radec_obs is not None and state is not None:
                px, py, pz, vx, vy, vz = state
                print(
                    f"Frame {i:>3}  DETECTED  centroid=({cx}, {cy}) -> RA={ra:.2f} deg, DEC={dec:.2f} deg  "
                    f"UKF pos=({px:.1f}, {py:.1f}, {pz:.1f}) km  vel=({vx:.3f}, {vy:.3f}, {vz:.3f}) km/s"
                )
            else:
                print(f"Frame {i:>3}  no detection")

        except Exception as e:
            print(f"Error processing frame {i}: {e}")

    return track


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on: {device}\n")

    if not os.path.exists(ZIP_PATH):
        print(f"Error: {ZIP_PATH} not found.")
        exit(1)

    print(f"Opening dataset archive {ZIP_PATH}...")
    z = zipfile.ZipFile(ZIP_PATH)

    # Load trained model
    model = load_model(MODEL_PATH, device)
    print()

    # Run the full pipeline
    track = run_pipeline(z, model, device, total_frames=20)

    # Summary
    detections = [r for r in track if r["detected"]]
    print(f"\nSummary: {len(detections)} detections out of {len(track)} frames.")

    if detections:
        final = detections[-1]
        print(f"Final UKF 6-DOF state estimate: {final['state']}")
        print("  [X, Y, Z, Vx, Vy, Vz] (X/Y/Z in km, Vx/Vy/Vz in km/s)")