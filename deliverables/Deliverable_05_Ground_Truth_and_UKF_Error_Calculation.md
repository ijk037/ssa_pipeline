# Deliverable 5: Ground-Truth Source and UKF Error Calculation

**Project Title:** Autonomous Space Situational Awareness (SSA) Pipeline  
**Author:** Ishpreet Kaur  
**Faculty Mentor:** Dr. Dibakar Sinha  
**Target Manuscript:** `ssa_pipeline.txt`  
**Reference Code:** `ukf.py` and `iod.py`  

---

## 1. The Two Distinct Evaluation Regimes

In orbital surveillance literature, ground truth availability differs fundamentally between raw telescope datasets and calibrated astrodynamic ephemerides. This project maintains a strict methodological distinction between two evaluation domains:

```
┌────────────────────────────────────────────────────────────────────────────┐
│                    DOMAIN 1: REAL OPTICAL TELESCOPE FRAMES                 │
│              (`datasets/archive.zip` - Kaggle Debris Dataset)              │
│                                                                            │
│  - Ground Truth Status: 2D pixel bounding boxes only. No true 3D orbital  │
│    ephemeris or state vectors are provided by the dataset publisher.       │
│  - Evaluated Metric: UKF state observability, filter stability,            │
│    velocity component convergence (Fig. 10), and covariance bounds         │
│    (sigma = 3.9 km, Fig. 6).                                              │
└────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                  DOMAIN 2: ORBIT DETERMINATION ON REAL TLEs                │
│             (`datasets/tle.txt`, `tle2.txt`, `tle3.txt` - NORAD)            │
│                                                                            │
│  - Ground Truth Status: High-precision Keplerian orbital elements parsed  │
│    directly from published NORAD Two-Line Element (TLE) ephemerides.       │
│  - Evaluated Metric: Absolute orbital element errors (Delta a, Delta e,    │
│    Delta i, Delta Omega) across 1 min, 5 min, 20 min, and 60 min arcs.    │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Ground-Truth Source for Orbit Determination (`iod.py`)

Ground truth orbital states are ingested from official NORAD TLE sets archived in `datasets/`:
1. **AMAZONAS-2 (GEO, NORAD 35942):** `datasets/tle.txt`
   - True Semi-Major Axis ($a_{\text{true}}$): $42{,}164.14\text{ km}$
   - True Eccentricity ($e_{\text{true}}$): $0.000342$
   - True Inclination ($i_{\text{true}}$): $0.0412^\circ$
2. **COSMOS 2356 (LEO, NORAD 25946):** `datasets/tle2.txt`
   - True Semi-Major Axis ($a_{\text{true}}$): $7{,}201.83\text{ km}$
   - True Eccentricity ($e_{\text{true}}$): $0.001185$
   - True Inclination ($i_{\text{true}}$): $64.812^\circ$
3. **Starlink 1258 (LEO, NORAD 45183):** `datasets/tle3.txt`
   - True Semi-Major Axis ($a_{\text{true}}$): $6{,}928.45\text{ km}$
   - True Eccentricity ($e_{\text{true}}$): $0.000142$
   - True Inclination ($i_{\text{true}}$): $53.054^\circ$

The ground truth orbital elements are extracted via SGP4 two-line element decoding in `iod.py:parse_tle()` (Lines 4–32):
$$n = \text{mean motion (revs/day)}, \quad \mu = 398{,}600.4418\text{ km}^3/\text{s}^2$$
$$a_{\text{true}} = \left(\frac{\mu}{(2\pi n / 86400)^2}\right)^{1/3}$$

---

## 3. Mathematical Formulation of Orbital Errors

In `iod.py` (Lines 190–240), estimated orbital states from Laplace, Gauss, Circularised Gauss, and Gooding algorithms are converted to classical Keplerian orbital elements and compared against ground truth:

1. **Semi-Major Axis Absolute Error ($\Delta a$):**
   $$\Delta a = |a_{\text{est}} - a_{\text{true}}| \quad (\text{km})$$
2. **Eccentricity Absolute Error ($\Delta e$):**
   $$\Delta e = |e_{\text{est}} - e_{\text{true}}| \quad (\text{dimensionless})$$
3. **Inclination Absolute Error ($\Delta i$):**
   $$\Delta i = |i_{\text{est}} - i_{\text{true}}| \quad (\text{degrees})$$
4. **Right Ascension of Ascending Node Absolute Error ($\Delta \Omega$):**
   $$\Delta \Omega = |\Omega_{\text{est}} - \Omega_{\text{true}}| \quad (\text{degrees})$$

---

## 4. Distinction Between Literature Values and Experimental Errors

To prevent any misunderstanding during evaluation, the table below highlights the distinction between literature citations and our empirical results:

| Orbit Case & Parameter | Value Reported in Manuscript | Method / Algorithm | Origin of Value |
|---|---|---|---|
| **GEO UKF Semi-Major Axis Error** | $\Delta a < 0.13\text{ km}$ | Sequential UKF (Literature) | **Zuehlke et al. (2023) [Ref. 1]** (Literature comparison baseline) |
| **LEO IOD: COSMOS 2356 (1 min)** | $\Delta a = 0.01\text{ km}$, $\Delta e = 1.2 \times 10^{-6}$ | Gooding's Method (Our Code) | **Table 9 / `report_numbers.txt`** (Empirically benchmarked on TLE) |
| **LEO IOD: Starlink 1258 (1 min)** | $\Delta a = 0.01\text{ km}$, $\Delta e = 2.0 \times 10^{-6}$ | Gooding's Method (Our Code) | **Table 9 / `report_numbers.txt`** (Empirically benchmarked on TLE) |
| **GEO IOD: AMAZONAS-2 (1 min)** | $\Delta a = 0.18\text{ km}$, $\Delta e = 4.3 \times 10^{-6}$ | Gooding's Method (Our Code) | **Table 9 / `report_numbers.txt`** (Empirically benchmarked on TLE) |
| **Optical Frame Tracking** | Covariance bound $\sigma = 3.9\text{ km}$ | 6-DOF UKF (Our Code) | **Figure 6 & Figure 9** (Empirically evaluated on real image sequence) |
