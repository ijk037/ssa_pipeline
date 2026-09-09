import os
import zipfile
import numpy as np
import cv2
import torch

from cnn_model import SimpleCNN, detect_candidates
from astrometry import AstrometricSolver
from ukf import SatelliteTracker

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ZIP_PATH = os.path.join(BASE_DIR, "datasets", "archive.zip")
MODEL_PATH = os.path.join(BASE_DIR, "satellite_cnn.pth")
PATCH_SIZE = 64
IMG_SIZE = 512  # Real images are 512x512


def run_real_world_validation():
    print("================================================================")
    print("REAL-WORLD SPACE DEBRIS PIPELINE VALIDATION")
    print("================================================================")
    
    if not os.path.exists(ZIP_PATH):
        print(f"Error: {ZIP_PATH} not found.")
        print("Please place the Kaggle space debris dataset 'archive.zip' in datasets/ folder.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading trained CNN patch classifier from {MODEL_PATH}...")
    model = SimpleCNN().to(device)
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Failed to load model: {e}")
        return

    print(f"Opening dataset archive {ZIP_PATH}...")
    z = zipfile.ZipFile(ZIP_PATH)

    print("\nRunning single-frame detection and UKF tracking on real-world debris frames:")
    print("----------------------------------------------------------------")
    
    solver = AstrometricSolver(image_size=IMG_SIZE)
    station_pos = np.array([6378.137, 0.0, 0.0])
    tracker = SatelliteTracker(dt=1.0, station_pos=station_pos)
    
    total_images = 10
    total_detections = 0
    
    for i in range(total_images):
        try:
            # Read single test frame directly from zip
            img_data = z.read(f"debris-detection/test/{i}.jpg")
            img = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_GRAYSCALE)
            
            # Step 1: Detect candidate blobs using White-hat + thresholding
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
                    
                    if prob >= 0.25:
                        verified_centroids.append((cy, cx, prob))
            
            # Step 3: Astrometric Plate-Solving & UKF Tracking
            radec_obs = None
            if len(verified_centroids) > 0:
                best_debris = max(verified_centroids, key=lambda x: x[2])
                cy, cx, prob = best_debris
                
                ra, dec = solver.pixel_to_radec(cx, cy)
                radec_obs = np.array([ra, dec])
                total_detections += 1
                
                state = tracker.update(radec_obs)
                
                if state is not None:
                    px, py, pz, vx, vy, vz = state
                    print(f"Frame {i:>2} | VERIFIED DEBRIS (prob={prob:.2f}) | px=({cx}, {cy}) -> RA={ra:.2f} deg, DEC={dec:.2f} deg")
                    print(f"         | UKF State: Pos=[{px:.1f}, {py:.1f}, {pz:.1f}] km | Vel=[{vx:.3f}, {vy:.3f}, {vz:.3f}] km/s")
            else:
                tracker.update(None)
                print(f"Frame {i:>2} | No Verified Debris Found")
                
        except Exception as e:
            print(f"Error processing frame {i}: {e}")

    print("----------------------------------------------------------------")
    print(f"Validation Complete. Processed {total_images} frames, detected and tracked debris in {total_detections} frames.")
    print("================================================================")


if __name__ == "__main__":
    run_real_world_validation()
