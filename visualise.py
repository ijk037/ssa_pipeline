import os
import zipfile
import numpy as np
import cv2
import torch

from cnn_model import SimpleCNN, detect_candidates
from astrometry import AstrometricSolver
from ukf import hx, SatelliteTracker

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
ZIP_PATH   = os.path.join(BASE_DIR, "datasets", "archive.zip")
MODEL_PATH = os.path.join(BASE_DIR, "satellite_cnn.pth")
IMG_SIZE   = 512
PATCH_SIZE = 64


def draw_sci_fi_reticle(img, cx, cy, size=15, color=(0, 0, 255), thickness=1):
    """
    Draws a premium targeting reticle at native canvas resolution
    so it remains crisp and unscaled.
    """
    cv2.circle(img, (cx, cy), 2, color, -1)
    
    # Top-Left Bracket
    cv2.line(img, (cx - size, cy - size), (cx - size + 6, cy - size), color, thickness)
    cv2.line(img, (cx - size, cy - size), (cx - size, cy - size + 6), color, thickness)
    
    # Top-Right Bracket
    cv2.line(img, (cx + size, cy - size), (cx + size - 6, cy - size), color, thickness)
    cv2.line(img, (cx + size, cy - size), (cx + size, cy - size + 6), color, thickness)
    
    # Bottom-Left Bracket
    cv2.line(img, (cx - size, cy + size), (cx - size + 6, cy + size), color, thickness)
    cv2.line(img, (cx - size, cy + size), (cx - size, cy + size - 6), color, thickness)
    
    # Bottom-Right Bracket
    cv2.line(img, (cx + size, cy + size), (cx + size - 6, cy + size), color, thickness)
    cv2.line(img, (cx + size, cy + size), (cx + size, cy + size - 6), color, thickness)


def run_visualizer():
    print("================================================================")
    print("IMPROVED REAL-WORLD SPACE DEBRIS TRACKING SIMULATOR (HUD)")
    print("================================================================")
    print("Controls: SPACE = Pause/Resume  |  S = Save Screenshot  |  Q = Quit")
    print("================================================================")

    if not os.path.exists(ZIP_PATH):
        print(f"Error: {ZIP_PATH} not found.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleCNN().to(device)
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()
        print("CNN Classifier loaded successfully.")
    except Exception as e:
        print(f"Failed to load model: {e}")
        return

    # Initialize resizable window
    win_name = "Space Debris Real-Time Tracker"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 800, 800)

    z = zipfile.ZipFile(ZIP_PATH)
    
    # Get total number of test files
    test_files = [f for f in z.namelist() if f.startswith("debris-detection/test/") and f.endswith(".jpg")]
    total_frames = len(test_files)

    solver = AstrometricSolver(image_size=IMG_SIZE)
    station_pos = np.array([6378.137, 0.0, 0.0])
    tracker = SatelliteTracker(dt=1.0, station_pos=station_pos)

    # Trail history (in original 512x512 pixel space)
    trail = []
    
    paused = False
    i = 0

    while i < total_frames:
        if not paused:
            try:
                # 1. Query current window size dynamically
                try:
                    rect = cv2.getWindowImageRect(win_name)
                    win_w, win_h = rect[2], rect[3]
                    if win_w <= 0 or win_h <= 0:
                        win_w, win_h = IMG_SIZE, IMG_SIZE
                except Exception:
                    win_w, win_h = IMG_SIZE, IMG_SIZE

                # Load raw 512x512 frame
                img_data = z.read(f"debris-detection/test/{i}.jpg")
                img = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_GRAYSCALE)
                
                # 2. Resize background image while maintaining 1:1 aspect ratio
                scale = min(win_w / IMG_SIZE, win_h / IMG_SIZE)
                new_w = int(IMG_SIZE * scale)
                new_h = int(IMG_SIZE * scale)
                img_scaled = cv2.resize(img, (new_w, new_h))
                
                # Center background image in window
                dx = (win_w - new_w) // 2
                dy = (win_h - new_h) // 2
                
                # Render background to canvas
                canvas = np.zeros((win_h, win_w, 3), dtype=np.uint8)
                canvas[dy:dy+new_h, dx:dx+new_w] = cv2.cvtColor(img_scaled, cv2.COLOR_GRAY2BGR)
                
                # Helper to map coordinates from 512x512 frame to current scaled canvas
                def map_to_canvas(px, py):
                    return int(px * scale + dx), int(py * scale + dy)
                
                # Step 1: Extract candidate spots in original frame
                candidates = detect_candidates(img)
                verified_centroids = []
                
                # Draw candidates (green circles) on scaled canvas
                for cy, cx in candidates:
                    ccx, ccy = map_to_canvas(cx, cy)
                    cv2.circle(canvas, (ccx, ccy), 10, (0, 200, 0), 1, lineType=cv2.LINE_AA)
                    
                    # Step 2: CNN Verification
                    if 32 <= cy < 480 and 32 <= cx < 480:
                        patch = img[cy-32:cy+32, cx-32:cx+32]
                        patch_norm = patch.astype(np.float32) / 255.0
                        
                        tensor = torch.tensor(patch_norm).unsqueeze(0).unsqueeze(0).to(device)
                        with torch.no_grad():
                            logits = model(tensor)
                            prob = torch.softmax(logits, dim=1)[0][1].item()
                        
                        if prob >= 0.5:
                            verified_centroids.append((cy, cx, prob))
                
                # Step 3: Solve Astrometry & Update UKF
                radec_obs = None
                if len(verified_centroids) > 0:
                    best_debris = max(verified_centroids, key=lambda x: x[2])
                    cy, cx, prob = best_debris
                    
                    ra, dec = solver.pixel_to_radec(cx, cy)
                    radec_obs = np.array([ra, dec])
                    
                    # Draw crisp reticle on verified debris in canvas space
                    ccx, ccy = map_to_canvas(cx, cy)
                    draw_sci_fi_reticle(canvas, ccx, ccy, size=18, color=(0, 0, 255), thickness=2)
                    cv2.putText(canvas, f"LOCK: {prob*100:.1f}%", (ccx + 22, ccy - 8), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1, lineType=cv2.LINE_AA)
                
                state = tracker.update(radec_obs)
                
                # Step 4: Map UKF estimated 3D state back to 2D pixel space
                if state is not None:
                    est_ra_dec = hx(state, station_pos)
                    est_ra = np.degrees(est_ra_dec[0])
                    est_dec = np.degrees(est_ra_dec[1])
                    est_x, est_y = solver.radec_to_pixel(est_ra, est_dec)
                    
                    if 0 <= est_x < IMG_SIZE and 0 <= est_y < IMG_SIZE:
                        trail.append((int(est_x), int(est_y)))
                        
                    # Scale covariance radius for display
                    pos_variance = np.trace(tracker.ukf.P[0:3, 0:3])
                    std_dev = np.sqrt(pos_variance)
                    covariance_radius = int(std_dev * 1.5 * scale)
                    
                    tx, ty = map_to_canvas(est_x, est_y)
                    if covariance_radius > 5:
                        cv2.circle(canvas, (tx, ty), covariance_radius, (255, 255, 0), 1, lineType=cv2.LINE_AA)
                        cv2.putText(canvas, f"COV: {std_dev:.1f} km", (tx + 15, ty + 18), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1, lineType=cv2.LINE_AA)
                
                # Draw estimated trajectory trail on canvas space
                if len(trail) > 1:
                    for t_idx in range(len(trail) - 1):
                        pt1 = map_to_canvas(trail[t_idx][0], trail[t_idx][1])
                        pt2 = map_to_canvas(trail[t_idx+1][0], trail[t_idx+1][1])
                        cv2.line(canvas, pt1, pt2, (255, 255, 0), 2, lineType=cv2.LINE_AA)
                
                # Draw HUD Panel (Translucent Blue Panel) at FIXED size & resolution
                panel_w, panel_h = 342, 147
                hud_panel = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
                cv2.rectangle(hud_panel, (0, 0), (panel_w, panel_h), (20, 10, 5), -1)
                
                # Render HUD text details at 1:1 crisp size
                cv2.putText(hud_panel, "SPACE SITUATIONAL AWARENESS HUD", (10, 20), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, lineType=cv2.LINE_AA)
                cv2.line(hud_panel, (10, 26), (330, 26), (0, 255, 255), 1)
                
                cv2.putText(hud_panel, f"FRAME : {i:>02}/{total_frames:>02}", (12, 42), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, lineType=cv2.LINE_AA)
                cv2.putText(hud_panel, f"RSO CANDIDATES : {len(candidates):>2}", (12, 59), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1, lineType=cv2.LINE_AA)
                
                if state is not None:
                    px, py, pz, vx, vy, vz = state
                    speed = np.linalg.norm([vx, vy, vz])
                    cv2.putText(hud_panel, f"ECI POS : [{px:+.1f}, {py:+.1f}, {pz:+.1f}] km", (12, 78), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, lineType=cv2.LINE_AA)
                    cv2.putText(hud_panel, f"ECI VEL : [{vx:+.3f}, {vy:+.3f}, {vz:+.3f}] km/s", (12, 95), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, lineType=cv2.LINE_AA)
                    cv2.putText(hud_panel, f"ORBIT VELOCITY: {speed:.3f} km/s", (12, 111), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, lineType=cv2.LINE_AA)
                    cv2.putText(hud_panel, "TRACK STATUS: LOCK / CONVERGING", (12, 134), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1, lineType=cv2.LINE_AA)
                else:
                    cv2.putText(hud_panel, "TRACK STATUS: SCANNING", (12, 134), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1, lineType=cv2.LINE_AA)
                
                # Blend the HUD panel onto the top-left of the scaled canvas
                # (10 pixels offset from borders)
                roi = canvas[10:10+panel_h, 10:10+panel_w]
                cv2.addWeighted(hud_panel, 0.85, roi, 0.15, 0, roi)
                
                # Show final composite image
                cv2.imshow(win_name, canvas)
                i += 1
                
            except Exception as e:
                print(f"Error drawing frame {i}: {e}")
                i += 1
        
        # Capture input
        key = cv2.waitKey(200) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' '):
            paused = not paused
            print("Playback paused..." if paused else "Playback resumed...")
        elif key == ord('s'):
            filename = f"screenshot_frame_{i}.png"
            cv2.imwrite(filename, canvas)
            print(f"Screenshot saved to {filename}")

    cv2.destroyAllWindows()
    print("Visualizer closed.")


if __name__ == "__main__":
    run_visualizer()
