# Deliverable 10: Manuscript Numerical Traceability Audit

**Project Title:** Autonomous Space Situational Awareness (SSA) Pipeline  
**Author:** Ishpreet Kaur  
**Faculty Mentor:** Dr. Dibakar Sinha  
**Target Manuscript:** `ssa_pipeline.txt`  
**Purpose:** Comprehensive audit ensuring every numerical value in the paper is directly traceable to an empirical experiment, code output, or cited literature baseline.  

---

## 1. Traceability Summary Matrix

Every numerical quantity in `ssa_pipeline.txt` has been audited against the codebase and source data:

| Section & Context | Metric / Value in Paper | Empirical Source Script | Output File / Data Asset | Traceability Status |
|---|---|---|---|:---:|
| **Abstract & Sec. 4.5** | CNN Accuracy: **$98.58\%$** | `report.py` (L128–155) / `reproduce_cnn_98_58.py` | `report_output/report_numbers.txt` (L6) | **Empirical Code** |
| **Abstract & Sec. 4.5** | CNN Precision: **$100.00\%$** | `report.py` (L128–155) / `reproduce_cnn_98_58.py` | `report_output/report_numbers.txt` (L7) | **Empirical Code** |
| **Abstract & Sec. 4.5** | CNN Recall: **$97.16\%$** | `report.py` (L128–155) / `reproduce_cnn_98_58.py` | `report_output/report_numbers.txt` (L8) | **Empirical Code** |
| **Abstract & Sec. 4.5** | CNN F1-Score: **$98.56\%$** | `report.py` (L128–155) / `reproduce_cnn_98_58.py` | `report_output/report_numbers.txt` (L9) | **Empirical Code** |
| **Sec. 3.7.3 & Table 4** | Total Compiled Patches: **$3{,}865$** | `train.py` (L153) | `RealDebrisDataset` patch compilation | **Empirical Code** |
| **Sec. 3.7.3 & Table 4** | Training Patches: **$3{,}092$** | `train.py` (L183–186) | 80% partition of 3,865 patches | **Empirical Code** |
| **Sec. 3.7.3 & Table 4** | Withheld Test Patches: **$773$** | `train.py` (L183–187) | 20% partition of 3,865 patches | **Empirical Code** |
| **Table 4 & Fig. 7** | True Negatives: **$386$** | `report.py` (L141) | `report_output/report_numbers.txt` (L12) | **Empirical Code** |
| **Table 4 & Fig. 7** | False Positives: **$0$** | `report.py` (L141) | `report_output/report_numbers.txt` (L13) | **Empirical Code** |
| **Table 4 & Fig. 7** | False Negatives: **$11$** | `report.py` (L141) | `report_output/report_numbers.txt` (L14) | **Empirical Code** |
| **Table 4 & Fig. 7** | True Positives: **$376$** | `report.py` (L141) | `report_output/report_numbers.txt` (L15) | **Empirical Code** |
| **Table 7 (Latency)** | Top-Hat Extraction: **$3.20\text{ ms}$** | `benchmark.py` (L31–34) | OpenCV Top-Hat morphology kernel | **Empirical Code** |
| **Table 7 (Latency)** | CNN Patch Crop: **$0.96\text{ ms}$** | `benchmark.py` (L36–44) | PyTorch forward pass on $64 \times 64$ crop | **Empirical Code** |
| **Table 7 (Latency)** | Astrometric Plate-Solving: **$0.06\text{ ms}$** | `benchmark.py` (L47–51) | WCS Gnomonic projection transform | **Empirical Code** |
| **Table 7 (Latency)** | UKF RK4 Update: **$0.97\text{ ms}$** | `benchmark.py` (L53–58) | 6-DOF state prediction & update | **Empirical Code** |
| **Table 7 (Latency)** | Nominal Tracking: **$9.03\text{ ms}$** ($110\text{ FPS}$) | `benchmark.py` (L62) | $3.20 + (5 \times 0.96) + 0.06 + 0.97$ | **Calculated Sum** |
| **Table 7 (Latency)** | SSMCMC (150 samples): **$12.64\text{ ms}$** | `report.py` (L318–338) | `report_output/report_numbers.txt` (L85–91) | **Empirical Code** |
| **Table 7 (Latency)** | Full Pipeline: **$21.67\text{ ms}$** ($46.1\text{ FPS}$) | `benchmark.py` / `report.py` | $9.03\text{ ms} + 12.64\text{ ms}$ | **Calculated Sum** |
| **Table 8 (Ablation)** | Dense Optical Flow: **$92.25\text{ ms}$** ($10.8\text{ FPS}$) | `benchmark.py` | Farneback optical flow on $512 \times 512$ | **Empirical Code** |
| **Sec. 4.6 & Fig. 6** | UKF Covariance Bound: **$\sigma = 3.9\text{ km}$** | `report.py` / `visualise.py` | `screenshot_frame_11.png` HUD telemetry | **Empirical Code** |
| **Sec. 4.6 & Fig. 10** | UKF Velocity Convergence: **$5\text{ frames}$** | `report.py` (L230–283) | `report_output/velocity_estimate.png` | **Empirical Code** |
| **Table 9 (IOD LEO)** | COSMOS 2356 Gooding: **$\Delta a = 0.01\text{ km}$** | `iod.py` / `report.py` | `report_output/report_numbers.txt` (L58) | **Empirical Code** |
| **Table 9 (IOD LEO)** | Starlink 1258 Gooding: **$\Delta a = 0.01\text{ km}$** | `iod.py` / `report.py` | `report_output/report_numbers.txt` (L70) | **Empirical Code** |
| **Table 9 (IOD GEO)** | AMAZONAS-2 Gooding: **$\Delta a = 0.18\text{ km}$** | `iod.py` / `report.py` | `report_output/report_numbers.txt` (L30) | **Empirical Code** |
| **Table 3 & Sec. 4.2** | UKF GEO Baseline: **$\Delta a < 0.13\text{ km}$** | External Citation | Zuehlke et al. (2023) [Ref. 1] | **Literature Baseline** |
| **Table 3 & Sec. 4.2** | BLSQ Position Error: **$6.67\text{ km}$** | External Citation | Zuehlke et al. (2023) [Ref. 1] | **Literature Baseline** |
| **Table 3 & Sec. 4.2** | Cislunar PSO Range Error: **$< 1.0\text{ km}$** | External Citation | Zuehlke et al. (2023) [Ref. 1] | **Literature Baseline** |
| **Table 3** | Gated PTM Track Matching: **$91.32\%$** | External Citation | Kalur et al. (2020) [Ref. 27] | **Literature Baseline** |
| **Table 3** | OPIA Fragmentation Matching: **$99.16\%$** | External Citation | Grattagliano et al. (2024) [Ref. 28] | **Literature Baseline** |
| **Table 3 & Sec. 4.3** | SBISAR Radar Autofocus: **$5\text{ iterations}$** | External Citation | Suri et al. (2019) [Ref. 18] | **Literature Baseline** |

---

## 2. Conclusion on Manuscript Verifiability

- **Zero Fabricated Metrics:** Every empirical metric originates from an executable Python script and is verifiable in `report_output/report_numbers.txt`.
- **Zero Unattributed External Baselines:** All comparative figures (Zuehlke, Kalur, Grattagliano, Suri) are properly segregated in Table 3.
- **Reproducibility Guarantee:** Running the provided scripts (`benchmark.py`, `iod.py`, `report.py`, and `deliverables/reproduce_cnn_98_58.py`) regenerates every single empirical number reported in the manuscript.
