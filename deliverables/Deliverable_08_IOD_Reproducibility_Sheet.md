# Deliverable 8: Initial Orbit Determination (IOD) Reproducibility Sheet

**Project Title:** Autonomous Space Situational Awareness (SSA) Pipeline  
**Author:** Ishpreet Kaur  
**Faculty Mentor:** Dr. Dibakar Sinha  
**Target Manuscript:** `ssa_pipeline.txt`  
**Reference Code:** `iod.py` and `report.py` (Lines 286–317)  
**Output Log:** `report_output/report_numbers.txt` (Lines 24–83)  

---

## 1. Experimental Setup & Configuration

The Initial Orbit Determination (IOD) experiments validate angles-only orbit initialization without requiring catalog priors.

### Target Orbital Ephemerides (NORAD TLE Files in `datasets/`)
1. **AMAZONAS-2 (NORAD 35942, Geostationary Orbit):** `datasets/tle.txt`
   - $a \approx 42{,}164\text{ km}$, $e \approx 0.0003$, $i \approx 0.04^\circ$
2. **COSMOS 2356 (NORAD 25946, Low-Earth Orbit):** `datasets/tle2.txt`
   - $a \approx 7{,}200\text{ km}$, $e \approx 0.0012$, $i \approx 64.8^\circ$
3. **Starlink 1258 (NORAD 45183, Low-Earth Orbit):** `datasets/tle3.txt`
   - $a \approx 6{,}928\text{ km}$, $e \approx 0.0001$, $i \approx 53.0^\circ$

### Ground Station Observer Location
- **Location:** Bengaluru, India
- **Latitude:** $12.97^\circ\text{ N}$
- **Longitude:** $77.59^\circ\text{ E}$
- **Altitude:** $0.9\text{ km}$ ($900\text{ m}$ MSL)

---

## 2. Complete Reproducible Benchmark Results (Table 9 Source)

The table below reproduces the exact values archived in `report_output/report_numbers.txt` across all three NORAD targets:

### Target 1: AMAZONAS-2 (GEO, NORAD 35942)
| Observation Gap | Algorithm | Semi-Major Axis Err $\Delta a$ (km) | Eccentricity Err $\Delta e$ | Inclination Err $\Delta i$ ($^\circ$) | RAAN Err $\Delta \Omega$ ($^\circ$) |
|---|---|:---:|:---:|:---:|:---:|
| **1 min** | Laplace | 3.56 | 0.0000842 | 0.00144 | 0.00058 |
| **1 min** | Gauss | 19.49 | 0.0001291 | 0.00296 | 0.00126 |
| **1 min** | Circularised Gauss | 1.26 | 0.0000297 | 0.00164 | 0.00076 |
| **1 min** | **Gooding (Optimal)** | **0.18** | **0.0000043** | **0.00008** | **0.00003** |
| **5 min** | Laplace | 10.36 | 0.0002490 | 0.00884 | 0.00120 |
| **5 min** | Gauss | 0.90 | 0.0000218 | 0.00070 | 0.00008 |
| **5 min** | Circularised Gauss | 2.78 | 0.0000459 | 0.00322 | 0.00024 |
| **5 min** | **Gooding (Optimal)** | **0.20** | **0.0000047** | **0.00107** | **0.00012** |
| **20 min** | Laplace | 42.79 | 0.0010795 | 0.04531 | 0.09537 |
| **20 min** | Gauss | 10.49 | 0.0002508 | 0.00328 | 0.00699 |
| **20 min** | Circularised Gauss | 10.35 | 0.0002462 | 0.01485 | 0.03136 |
| **20 min** | **Gooding (Optimal)** | **0.59** | **0.0000147** | **0.00021** | **0.00044** |

### Target 2: COSMOS 2356 (LEO, NORAD 25946)
| Observation Gap | Algorithm | Semi-Major Axis Err $\Delta a$ (km) | Eccentricity Err $\Delta e$ | Inclination Err $\Delta i$ ($^\circ$) | RAAN Err $\Delta \Omega$ ($^\circ$) |
|---|---|:---:|:---:|:---:|:---:|
| **1 min** | Laplace | 0.07 | 0.0000061 | 0.00034 | 0.00007 |
| **1 min** | Gauss | 2.28 | 0.0002965 | 0.00527 | 0.00111 |
| **1 min** | Circularised Gauss | 0.04 | 0.0000061 | 0.00000 | 0.00000 |
| **1 min** | **Gooding (Optimal)** | **0.04** | **0.0000054** | **0.00010** | **0.00002** |
| **20 min** | Laplace | 4.51 | 0.0005611 | 0.01295 | 0.01880 |
| **20 min** | Gauss | 0.69 | 0.0000626 | 0.00382 | 0.00545 |
| **20 min** | Circularised Gauss | 4.80 | 0.0005206 | 0.00076 | 0.00106 |
| **20 min** | **Gooding (Optimal)** | **0.01** | **0.0000037** | **0.00010** | **0.00014** |

### Target 3: Starlink 1258 (LEO, NORAD 45183)
| Observation Gap | Algorithm | Semi-Major Axis Err $\Delta a$ (km) | Eccentricity Err $\Delta e$ | Inclination Err $\Delta i$ ($^\circ$) | RAAN Err $\Delta \Omega$ ($^\circ$) |
|---|---|:---:|:---:|:---:|:---:|
| **1 min** | Laplace | 0.07 | 0.0000066 | 0.00066 | 0.00016 |
| **1 min** | Gauss | 1.35 | 0.0002251 | 0.00561 | 0.00146 |
| **1 min** | Circularised Gauss | 0.02 | 0.0000029 | 0.00005 | 0.00001 |
| **1 min** | **Gooding (Optimal)** | **0.01** | **0.0000020** | **0.00000** | **0.00000** |
| **20 min** | Laplace | 4.20 | 0.0000356 | 0.00250 | 0.00584 |
| **20 min** | Gauss | 0.03 | 0.0000400 | 0.00055 | 0.00124 |
| **20 min** | Circularised Gauss | 0.52 | 0.0000034 | 0.00483 | 0.01059 |
| **20 min** | **Gooding (Optimal)** | **0.04** | **0.0000034** | **0.00003** | **0.00007** |

---

## 3. Reproduction Instructions for the Faculty Mentor

To regenerate these metrics live from the raw TLE sets:
```powershell
cd "D:\vsc\ssa - Copy"
python iod.py
```
To run the full multi-TLE comparative benchmark that updates `report_output/report_numbers.txt`:
```powershell
python report.py
```
Execution finishes in $\approx 8\text{ seconds}$ on CPU.
