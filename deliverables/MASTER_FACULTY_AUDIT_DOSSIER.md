# Space Situational Awareness (SSA) Pipeline: Master Faculty Audit Dossier

**Author:** Ishpreet Kaur  
**Faculty Mentor:** Dr. Dibakar Sinha  
**Target Manuscript:** `ssa_pipeline.txt`  
**Date of Audit:** September 2026  
**Repository Path:** `D:\vsc\ssa - Copy`  

---

## Executive Summary

This Master Audit Dossier consolidates all 10 deliverables requested by the faculty mentor for the manuscript validation and audit milestone. Every deliverable is backed by reproducible scripts, canonical numerical logs, and real datasets archived in this repository.

No unmodeled future modules (SBISAR radar processing, cislunar CR3BP dynamics) are claimed as completed software. All external prior art metrics are strictly segregated into literature comparison baselines.

---

## Deliverables Index

| Deliverable ID | Deliverable Title | Generated Document / Code File | Verification Source & Method |
|:---:|---|---|---|
| **Deliverable 1** | **Claim–Evidence–Code Audit Sheet** | [`Deliverable_01_Claim_Evidence_Code_Audit.md`](file:///D:/vsc/ssa%20-%20Copy/deliverables/Deliverable_01_Claim_Evidence_Code_Audit.md) | Exhaustive 7-claim matrix mapping every paper claim to exact code functions in `cnn_model.py`, `astrometry.py`, `ukf.py`, and `iod.py`. |
| **Deliverable 2** | **Validation vs. Withheld Test Set Correction** | [`Deliverable_02_Validation_vs_Test_Set_Correction.md`](file:///D:/vsc/ssa%20-%20Copy/deliverables/Deliverable_02_Validation_vs_Test_Set_Correction.md) | Terminology audit distinguishing the 3,092 training partition from the 773 unaugmented holdout test partition with zero data leakage. |
| **Deliverable 3** | **Exact 800-Source-Frame Split Documentation** | [`Deliverable_03_Exact_800_Frame_Split_Documentation.md`](file:///D:/vsc/ssa%20-%20Copy/deliverables/Deliverable_03_Exact_800_Frame_Split_Documentation.md) | Numerical accounting of 400 Kaggle + 400 Roboflow frames, 32-px margin filtering, and 50/50 balance yielding 3,865 patches ($3{,}092 + 773$). |
| **Deliverable 4** | **Traceable Raw-Image-to-Orbit Example** | [`Deliverable_04_Traceable_Raw_Image_To_Orbit_Example.md`](file:///D:/vsc/ssa%20-%20Copy/deliverables/Deliverable_04_Traceable_Raw_Image_To_Orbit_Example.md) | Complete step-by-step trace of Frame 0 (`debris-detection/test/0.jpg`) through Top-Hat $\to$ CNN $\to$ WCS $\to$ 6-DOF UKF orbit state vector. |
| **Deliverable 5** | **Ground-Truth Source & UKF Error Calculation** | [`Deliverable_05_Ground_Truth_and_UKF_Error_Calculation.md`](file:///D:/vsc/ssa%20-%20Copy/deliverables/Deliverable_05_Ground_Truth_and_UKF_Error_Calculation.md) | Clarification separating image-plane tracking stability ($\sigma = 3.9\text{ km}$) from NORAD TLE ground truth used in angles-only IOD benchmarks. |
| **Deliverable 6** | **Repeated Runtime Benchmark** | [`Deliverable_06_Repeated_Runtime_Benchmark.md`](file:///D:/vsc/ssa%20-%20Copy/deliverables/Deliverable_06_Repeated_Runtime_Benchmark.md) | Multi-trial CPU profiling on AMD Ryzen 5 measuring mean $\pm$ std dev latencies across 50–200 iterations for all pipeline stages. |
| **Deliverable 7** | **Explanation of Latency Inconsistencies** | [`Deliverable_07_Latency_Inconsistencies_Correction.md`](file:///D:/vsc/ssa%20-%20Copy/deliverables/Deliverable_07_Latency_Inconsistencies_Correction.md) | Reconciles discrepancies between Table 7 ($3.20\text{ ms}$), Table 8 ($18.76\text{ ms}$), and Conclusion ($3.79\text{ ms}$ / $24.7\times$). |
| **Deliverable 8** | **IOD Experiment Reproducibility Sheet** | [`Deliverable_08_IOD_Reproducibility_Sheet.md`](file:///D:/vsc/ssa%20-%20Copy/deliverables/Deliverable_08_IOD_Reproducibility_Sheet.md) | Complete reproduction guide and exact error table matching Table 9 for AMAZONAS-2, COSMOS 2356, and Starlink 1258 via `iod.py`. |
| **Deliverable 9** | **CNN 98.58% Result Standalone Reproducer** | [`reproduce_cnn_98_58.py`](file:///D:/vsc/ssa%20-%20Copy/deliverables/reproduce_cnn_98_58.py)<br>[`Deliverable_09_CNN_Reproducibility_Guide.md`](file:///D:/vsc/ssa%20-%20Copy/deliverables/Deliverable_09_CNN_Reproducibility_Guide.md) | Executable Python script verifying $98.58\%$ accuracy, $100\%$ precision, and the $[386, 0; 11, 376]$ confusion matrix on `satellite_cnn.pth`. |
| **Deliverable 10** | **Manuscript Numerical Traceability Audit** | [`Deliverable_10_Manuscript_Numerical_Traceability_Audit.md`](file:///D:/vsc/ssa%20-%20Copy/deliverables/Deliverable_10_Manuscript_Numerical_Traceability_Audit.md) | Item-by-item verification table ensuring every number in `ssa_pipeline.txt` is traced to an empirical script or properly cited baseline. |

---

## Instructions for Verification

To verify all numerical outputs in under 30 seconds:
1. **Verify CNN Classification (98.58%):**
   ```powershell
   python deliverables/reproduce_cnn_98_58.py
   ```
2. **Verify Runtime Latency & Speedup:**
   ```powershell
   python benchmark.py
   ```
3. **Verify Angles-Only IOD Errors:**
   ```powershell
   python iod.py
   ```
4. **Verify Live Raw-Image-to-Orbit Tracking:**
   ```powershell
   python real_world_validation.py
   ```
