# Deliverable 1: Complete Claim–Evidence–Code Audit Sheet

**Project Title:** Autonomous Space Situational Awareness (SSA) Pipeline  
**Author:** Ishpreet Kaur  
**Faculty Mentor:** Dr. Dibakar Sinha  
**Target Manuscript:** `ssa_pipeline.txt`  
**Evaluation Hardware:** AMD Ryzen 5 CPU @ 3.6 GHz, 32 GB RAM, Single-Threaded Execution  

---

## 1. Audit Scope & Categorization

To ensure rigorous academic integrity, all claims, formulations, and metrics in the manuscript are classified into three distinct categories:
- **Category A (Original Software & Empirical Experiments):** Subsystems and models developed, trained, and empirically benchmarked within this repository.
- **Category B (Integrated Prior Formulations):** Published mathematical formulations integrated into the software architecture (e.g., SSMCMC hypothesis pruner).
- **Category C (Literature Reference Baselines):** External published figures cited purely for comparative context. **No code exists for these, and they are not claimed as project contributions.**

---

## 2. Master Claim–Evidence–Code Verification Matrix

| Claim ID | Subsystem / Claim Description | Manuscript Location | Empirical Evidence in Paper | Implementation in Codebase | Execution Command / Script | Dataset / Ground Truth Source | Category & Audit Verdict |
|:---:|---|---|---|---|---|---|:---:|
| **C-01** | **Candidate Blob Detection:** Morphological Top-Hat filtering extracts candidate centroids in $< 3.2\text{ ms}$, achieving a $24.7\times$ speedup over dense optical flow with $100\%$ detection recall. | Section 3.6 (Lines 362–365), Section 4.6 (Table 7: Lines 598–615, Table 8: Lines 617–632) | Top-Hat latency: $3.20\text{ ms}$; Farneback flow: $92.25\text{ ms}$; Detection Recall: $100.0\%$. | Function `detect_candidates()` in `cnn_model.py` (Lines 44–71); benchmarked in `benchmark.py` | `python benchmark.py` | $512 \times 512$ optical telescope frames from `datasets/archive.zip` | **Category A**<br>*(Verified Code)* |
| **C-02** | **CNN Patch Verification:** Lightweight `SimpleCNN` ($1.05\text{M}$ parameters) verifies $64 \times 64$ crops with $98.58\%$ accuracy, $100.0\%$ precision ($0$ false alarms), and $97.16\%$ recall on withheld real debris crops ($0.96\text{ ms}$/crop). | Section 3.7 (Lines 472–550), Section 4.5 (Table 4: Lines 566–583), Fig. 7 (Lines 586–591), Fig. 8 (Lines 646–650) | Table 4 metrics: Acc: $98.58\%$, Prec: $100.0\%$, Rec: $97.16\%$, F1: $98.56\%$. Confusion Matrix: TN=$386$, FP=$0$, FN=$11$, TP=$376$. | Model `SimpleCNN` in `cnn_model.py`; dataset loader `RealDebrisDataset` in `train.py`; evaluated in `report.py` (Lines 128–155) | `python report.py`<br>or `python deliverables/reproduce_cnn_98_58.py` | $3{,}865$ total patches ($3{,}092$ train, $773$ withheld test) from Kaggle (`archive.zip`) and Roboflow (`archive (1).zip`). Model weights: `satellite_cnn.pth` | **Category A**<br>*(Verified Code)* |
| **C-03** | **Astrometric Plate-Solving:** Closed-form Gnomonic tangent-plane projection converts pixel centroids $(c_x, c_y)$ to celestial $(\alpha, \delta)$ Line-of-Sight vectors in $0.06\text{ ms}$. | Section 3.8 (Lines 425–471), Section 4.6 (Table 7: Line 608) | Table 7 runtime: $0.06\text{ ms}$ per candidate plate solution. | Class `AstrometricSolver` and method `pixel_to_radec()` in `astrometry.py` | `python benchmark.py` | WCS tangent plane projection ($F = 1200\text{ mm}$, pixel scale $1.55''/\text{px}$) | **Category A**<br>*(Verified Code)* |
| **C-04** | **6-DOF Orbit Estimation:** UKF with 4th-order Runge-Kutta (RK4) Keplerian propagation tracks 3D position and velocity $[X, Y, Z, V_x, V_y, V_z]$ with covariance bound $\sigma = 3.9\text{ km}$, converging in 5 frames. | Section 3.9 (Lines 525–548), Section 4.6 (Lines 634–665), Fig. 9 (Lines 652–659), Fig. 10 (Lines 660–665) | Fig. 9 (ECI trajectory), Fig. 10 (velocity convergence in 5 frames), Table 7 UKF update latency: $0.97\text{ ms}$. | Class `SatelliteTracker`, transition `fx()`, measurement model `hx()` in `ukf.py` | `python report.py`<br>or `python real_world_validation.py` | Sequential real telescope frames from `datasets/archive.zip` (`debris-detection/test/*.jpg`) | **Category A**<br>*(Verified Code)* |
| **C-05** | **Initial Orbit Determination (IOD):** Angles-only IOD algorithms (Gooding, Gauss, Circularised Gauss, Laplace) evaluate initial orbit parameters from short observation arcs (1–60 min). Gooding achieves $\Delta a \le 0.02\text{ km}$ on LEO orbits. | Section 4.8 (Lines 668–712), Table 9 (Lines 679–702) | Absolute errors for 1 min and 20 min arcs reported in Table 9 for AMAZONAS-2, COSMOS 2356, and Starlink 1258. | Class `OrbitDeterminator` and parser `parse_tle()` in `iod.py` | `python iod.py` | Real NORAD TLE ephemerides: `datasets/tle.txt`, `datasets/tle2.txt`, `datasets/tle3.txt` | **Category A**<br>*(Verified Code)* |
| **C-06** | **Multi-Target Data Association:** Smart Sampling MCMC (SSMCMC) prevents combinatorial explosion in crowded fields, executing in $10.09\text{ ms}$ (5 targets) to $28.96\text{ ms}$ (50 targets). | Section 3.10, Section 4.6 (Table 7: Line 611), `report_numbers.txt` (Lines 85–91) | Latency: 5 targets ($10.09\text{ ms}$), 10 targets ($9.12\text{ ms}$), 20 targets ($12.32\text{ ms}$), 50 targets ($28.96\text{ ms}$). | Class `SSMCMCSolver` in `data_association.py` | `python report.py` | Clustered multi-target track generation with measurement covariance | **Category B**<br>*(Integrated Formulation; Hussein et al., 2016)* |
| **C-07** | **End-to-End Autonomous Pipeline:** Complete closed-loop execution autonomously transforms raw telescope frames directly into 6-DOF ECI state vectors without manual intervention. | Section 4.4 (Lines 559–561), Section 5 (Lines 746–758), Fig. 6 (Lines 638–643) | Continuous tracking logs across 15/15 frames with active reticle locking and HUD telemetry display. | Main routine `run_pipeline()` in `main.py`; visualizer in `visualise.py` | `python main.py` | Frame sequence `debris-detection/test/*.jpg` from `datasets/archive.zip` | **Category A**<br>*(Verified Code)* |

---

## 3. Strict Attribution of Literature Baselines (Category C)

All external performance metrics mentioned in the manuscript are explicitly attributed as literature comparison points in Table 3 of the manuscript (Lines 308–328):

| Metric / Method Mentioned | Location in Manuscript | Primary Literature Citation | Status in Current Work | Reviewer / Faculty Clarification |
|---|---|---|---|---|
| **Sequential UKF GEO Error ($\Delta a < 0.13\text{ km}$)** | Section 4.2 (Line 552) | Zuehlke et al. (2023) [arXiv:2308.01234] | **Literature Baseline** | Benchmark cited from published GEO literature to illustrate expected UKF precision. |
| **Batch Least Squares ($6.67\text{ km}$, $3.62 \times 10^{-4}\text{ km/s}$)** | Section 4.2 (Line 553) | Zuehlke et al. (2023) | **Literature Baseline** | Classical baseline comparison for batch differential corrections. |
| **Cislunar PSO Trajectory Estimation ($< 1.0\text{ km}$)** | Section 4.2 (Line 554) & Section 5 (Line 724) | Zuehlke et al. (2023) | **Literature Baseline** | Theoretical discussion for future Earth-Moon $L_1/L_2$ cislunar tracking. No CR3BP code is implemented. |
| **Gated PTM Association ($91.32\%$)** | Table 3 (Line 323) | Kalur et al. (2020) | **Literature Baseline** | Prior art baseline for gated multi-target track association under dense clutter. |
| **OPIA Breakup Matching ($99.16\%$)** | Table 3 (Line 324) | Grattagliano et al. (2024) | **Literature Baseline** | External baseline for post-fragmentation debris matching. |
| **SBISAR Minimum-Entropy Autofocusing (5 Iterations)** | Section 4.3 (Lines 556–558) & Section 5 (Line 757) | Suri et al. (2019) | **Literature Baseline** | Radar imaging baseline cited in Related Works and Future Challenges. No radar simulation code is included. |

---

## 4. Ground Truth & Output File Cross-Reference

| Output File / Artifact | Location | Generating Script | Verified Ground-Truth Values |
|---|---|---|---|
| **Numerical Report Log** | `report_output/report_numbers.txt` | `report.py` | Accuracy: $98.58\%$, Precision: $100.00\%$, Recall: $97.16\%$, F1: $98.56\%$, TN: 386, FP: 0, FN: 11, TP: 376 |
| **Confusion Matrix Plot** | `report_output/confusion_matrix.png` | `report.py` (Lines 128–155) | 773 withheld real patches ($386$ background, $387$ debris) |
| **Training Curves Plot** | `report_output/training_curve.png` | `report.py` (Lines 46–123) | 15-epoch cross-entropy loss and accuracy curves |
| **6-DOF Orbit Path Plot** | `report_output/tracking_path.png` | `report.py` (Lines 161–225) | ECI Cartesian coordinates ($X$ vs. $Y$) across real observation frames |
| **Velocity Convergence Plot** | `report_output/velocity_estimate.png` | `report.py` (Lines 230–283) | 6-DOF velocity components ($V_x, V_y, V_z$) converging over observation arc |
| **Live HUD Screenshot** | `screenshot_frame_11.png` | `visualise.py` | Real-time visualizer showing verified debris lock and UKF covariance ($\sigma = 3.9\text{ km}$) |
