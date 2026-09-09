# Fully Autonomous Space Situational Awareness (SSA) Pipeline 🛰️🌌

An end-to-end Space Situational Awareness (SSA) pipeline designed to ingest noisy optical telescope images and output 6-DOF orbital states of Resident Space Objects (RSOs) under realistic sensor noise and data association constraints.

---

## 🌌 Problem Statement & Real-world Relevance

With the rapid expansion of megaconstellations and active space debris, the hazard of orbital collisions—known as the **Kessler Syndrome**—has become a critical threat to global satellite infrastructure, GPS navigation, communication networks, and manned space flight. 

This project aims to solve the key algorithmic and physical hurdles of Ground-Based Optical Space Tracking:
1. **Faint & Streaked Target Detection**: Identifying extremely low Signal-to-Noise Ratio (SNR) satellites and debris moving rapidly against dense star fields.
2. **Observational & Sensor Noise**: Modeling CCD blooming, image persistence, and CCD readout transfer smears.
3. **Data Association Bottlenecks**: Solving the combinatorial explosion ($O(10^{11})$ to $O(10^{33})$ hypotheses) when tracking multiple targets in dense clusters (e.g. LEO breakups).
4. **Astrometric Calibration**: Mapping local camera coordinates to Earth-Centered Inertial (ECI) Right Ascension (RA) and Declination (DEC) coordinates.
5. **Angle-Only Initial Orbit Determination (IOD)**: Estimating full 6-DOF orbital state vectors from brief line-of-sight angles.

---

## 🛠️ Tech Stack & Algorithms

* **Simulation Model**: Developed under realistic sensor conditions using the **PROXOR™** engine (CCD blooming, lag/persistence, unshuttered CCD transfer smear, intra-frame target motion smear).
* **Computer Vision**: OpenCV (Farneback dense optical flow and cross-correlation template matching).
* **Machine Learning**: PyTorch CNN (`SimpleCNN`) for verifying candidate patches and locating sub-pixel centroids.
* **Astrometric Solver**: Tangent plane (gnomonic) projection using WCS parameters mapping to celestial RA and DEC coordinates.
* **Data Association**: Smart Sampling Markov Chain Monte Carlo (**SSMCMC**) with Metropolis-Hastings sampler to maintain linear scalability.
* **Initial Orbit Determination (IOD)**: Laplace, Gauss, Circularised Gauss, and Gooding methods.
* **Orbital State Tracking**: 6-DOF **Unscented Kalman Filter (UKF)** for nonlinear orbital propagation and state updates.

---

## 🧬 System Architecture & Flow

```text
+------------------+     +-------------------+     +------------------+
| Raw Telescope    | --> | Preprocessing &   | --> | CNN Centroid     |
| Imagery          |     | Optical Flow      |     | Verification     |
+------------------+     +-------------------+     +------------------+
                                                            |
                                                            v
+------------------+     +-------------------+     +------------------+
| 6-DOF Unscented  | <-- | Data Association  | <-- | Astrometric      |
| Kalman Filter    |     | (SSMCMC Solver)   |     | Tangent Mapping  |
+------------------+     +-------------------+     +------------------+
```

1. **Preprocessing & Flow**: Compute dense Farneback optical flow and template matching to highlight potential targets and filter out stationary background stars.
2. **CNN Verification**: Extract local patches around candidate centroids and verify the presence of an RSO using a PyTorch classifier.
3. **Astrometric Calibration**: Map verified pixel coordinates to RA and DEC line-of-sight vectors.
4. **SSMCMC Data Association**: Map multiple observations to their corresponding tracks using a Metropolis-Hastings sampler.
5. **State Tracking (UKF)**: Update and filter orbital state estimates using a 6-DOF Unscented Kalman Filter.

---

## 🚀 Running the Project

### Prerequisites
* Python 3.8+
* PyTorch (`torch`, `torchvision`)
* OpenCV (`opencv-python`)
* NumPy

### Installation & Run
1. Install dependencies:
   ```bash
   pip install numpy opencv-python torch torchvision
   ```
2. Make sure your datasets (`datasets/archive.zip`) and trained model weight (`satellite_cnn.pth`) are placed in the root directory.
3. Run the end-to-end pipeline:
   ```bash
   python main.py
   ```
4. Run validation/benchmarks:
   ```bash
   python benchmark.py
   python real_world_validation.py
   ```

---

## 📂 Project Structure

* `main.py`: Main orchestration script loading data, executing candidate validation, mapping coordinates, and updating the UKF tracker.
* `cnn_model.py`: SimpleCNN architecture and centroid detection utilities.
* `astrometry.py`: Tangent plane projection and celestial coordinate mapping.
* `data_association.py`: SSMCMC data association algorithm using Metropolis-Hastings.
* `ukf.py`: 6-DOF Unscented Kalman Filter implementation.
* `iod.py`: Implementation of Laplace, Gauss, and Gooding Initial Orbit Determination methods.
* `preprocess.py`: Image filters, Farneback flow, and template matching.
* `manuscript.md`: Extensive research paper documenting the mathematical derivations, simulation parameters, and benchmark analysis.
