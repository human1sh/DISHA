# Project Specification: DISHA v3.0 — Satellite Geolocation Integrity & Environmental Sensor-Drift QA

> **Domain III (`4_Dynamics` — Climate SciML, Operations Research & Streaming State Estimation)**
> **Repo Root:** `/home/maverick/Research/8.AI+ML+DS+DL+NN/2_Projects/4_Dynamics/D3_DISHA`
> **Status:** Phase 1 Repurpose Spec Locked (`2026-12-26`) · Ready for Phase 2 Implementation in a fresh thread (`@SPEC.md`)

---

## 1. Objective & Scope
- **Goal:** Repurpose **DISHA** from a military anti-spoofing/TERCOM prototype (`ADB-2025 PDS 36 & 38`) into a commercial **SpaceTech Geolocation Integrity & Environmental Sensor-Drift QA** engine powered by your existing real **Indian IGS/NavIC RINEX (`IISC00IND`, `IITK00IND`)**, **`comma2k19` 10-Hz GNSS / 104-Hz IMU**, **`CartoDEM 30 m`**, **`1.71 m` EKF**, **`NIS+CUSUM` drift detector**, and **`7.7 kHz` C++17 particle filter**.
- **Two Concrete Commercial / Climate / SpaceTech Problems Solved:**
  1. **Satellite Geolocation & Ephemeris/Clock Integrity QA (`IISC00IND` Bengaluru & `IITK00IND` Kanpur Real RINEX + `CartoDEM 30 m`):** Detect gradual clock/ephemeris bias, ionospheric/multipath degradation, and terrain-projected geolocation drift before corrupted imagery poisons downstream ML pipelines *(directly connects to the 56 m Cartosat-3 RPC error discovered in `VISTAR v2.0` and Planet/Pixxel/GalaxEye L1B→L1C orthorectification QA!)*.
  2. **Continuous Environmental / Carbon-MRV & Survey-Fleet Sensor-Drift QA (`EKF` + `NIS+CUSUM` + `7.7 kHz` C++17 Filter):** Real-time state estimation and gradual calibration-drift / regime-shift detection on **(a) real `comma2k19` mobile mapping GNSS/IMU telemetry** (`1.71 m` EKF RMSE, `0.000` clean FPR) and **(b) real public environmental/ground-station telemetry** (e.g., CPCB/flux/weather station bias drift & flatline injection — exact MRV/data-quality problem at `Varaha`, `Alt Carbon`, `SatSure`, `Nika.eco`, and `Pravah`).
- **Success Criteria:**
  1. Preserve **100% of verified real-data benchmarks** (`comma2k19` 1.71 m EKF RMSE / 0.000 clean FPR, `IISC00IND` & `IITK00IND` RINEX observables, `7.7 kHz` C++17 particle filter, `NIS+CUSUM` ramp sensitivity `AUC 0.385 → 0.969` on `2.00 m/s` drift).
  2. Add a **Geolocation Drift Impact Module** translating GNSS/ephemeris/clock bias $\delta r(t)$ into ground-projected pixel shift ($\Delta x_{\text{px}}$ at 1 m / 5 m / 10 m GSD) and **Stanford-style Geolocation Integrity Charts** (Alert Limit vs Protection Level for L1B/L1C EO products).
  3. Add a **Real Environmental Telemetry Drift-QA Benchmark** applying the exact same `EKF + NIS+CUSUM` detector to real public station time series (step bias, slow calibration ramp, variance inflation, flatline sensor faults) with **disjoint train/test threshold calibration** and ROC-AUC / TPR / FPR / detection-latency reporting.
  4. Replace military/spoofing terminology (`ADB-2025 PDS 36/38`, "jamming/spoofing attack") across `README.md`, figures, and metrics with clean **Geolocation Integrity, Calibration Drift & Telemetry QA** terminology (keeping `gpsjam.org` framed accurately as **RF Interference (RFI) Monitoring for Civil Aviation & EO Downlinks**).
  5. Pass full `pytest -q` and C++ `disha_tercom` build/parity checks.
- **Non-Goals:**
  - Do NOT delete or break existing `cpp/disha_tercom.cpp` or real `data/rinex/` / `data/comma2k19/` / `data/cartodem/` assets!
  - No fake military scenarios; keep all evaluations strictly honest about real vs injected calibration-drift faults.

---

## 2. Architecture & Data Flow

### 2.1 Existing Assets Reused Directly (Already on Disk!)
- `data/rinex/IISC00IND_R_20251280000_01D_30S_MO.rnx`, `data/rinex/IITK00IND_R_20251280000_01D_30S_MO.rnx`, `BRDM00DLR_*.rnx.gz` — Real Indian IGS/NavIC ground reference station RINEX data (IISc Bengaluru & IIT Kanpur).
- `data/comma2k19/` — Real 10-Hz GNSS + 104-Hz IMU trajectories (`comma2k19_seg40_enu.csv`, `frame_*.npy`).
- `data/cartodem/` — Real ISRO `CartoDEM 30 m` tiles (`ladakh_ridge.tif`, `arunachal_valley.tif`).
- `data/gpsjam/` — Real civil RF-interference H3 grid snapshots over India.
- `cpp/disha_tercom.cpp` — Existing `7.7 kHz @ N=2,000` C++17 particle-filter / terrain-correlation kernel (`pybind11`).

### 2.2 Core Logic & Mathematical Formulation
1. **State Estimation & Innovation Residual (`EKF` + `NIS`):**
   - Linearized state-space model with state $x_k$, process covariance $Q_k$, measurement residual (innovation) $\nu_k = z_k - H_k \hat{x}_{k|k-1}$, and innovation covariance $S_k = H_k P_{k|k-1} H_k^\top + R_k$:
     $$\text{NIS}_k = \nu_k^\top S_k^{-1} \nu_k \sim \chi^2_d$$
2. **Sequential Gradual Calibration-Drift Detector (`Two-Sided / Vector CUSUM`):**
   - Catches slow calibration ramps that slip past instantaneous $\chi^2$ gates (where `NIS` alone had `AUC = 0.385` and `NIS+CUSUM` reached `AUC = 0.969`, `TPR = 0.980`):
     $$g_k^+ = \max\left(0,\; g_{k-1}^+ + (\text{NIS}_k - d - \kappa)\right), \quad \text{Alarm if } g_k^+ > h$$
   - Thresholds $(\kappa, h)$ tuned strictly on a disjoint calibration split (`ladakh_ridge` / clean baseline segment) and frozen for held-out evaluation (`arunachal_valley` / held-out real telemetry).
3. **EO Geolocation Error Propagation (`src/disha/geolocation_qa.py`):**
   - Map real `IISC00IND`/`IITK00IND` RINEX pseudorange/Doppler residuals and EKF position error $\|\delta r_k\|_2$ + off-nadir angle $\theta$ over `CartoDEM 30 m` slope $\alpha$ into ground-sample-distance (GSD) registration error:
     $$\Delta_{\text{ground}} = \sqrt{\|\delta r_{\text{horiz}}\|_2^2 + \left(\delta z \tan\theta\right)^2}, \quad \Delta_{\text{px}} = \frac{\Delta_{\text{ground}}}{\text{GSD}}$$
   - Outputs L1B/L1C QA pass/fail flags against `1-pixel` and `3-pixel` EO orthorectification SLAs (for 1 m, 5 m, and 10 m sensors) + Stanford Integrity diagram.
4. **Environmental / Carbon-MRV Telemetry Drift Benchmark (`src/disha/env_drift_qa.py`):**
   - Ingest clean real multi-sensor ground-station time series (or cached public Indian weather/AQ subset), inject realistic sensor-hardware fault modes *(slow linear calibration drift, sudden step offset after recalibration, stuck/flatline sensor, variance blowup)*, and benchmark **NIS-only vs NIS+CUSUM vs Rolling Z-Score** on ROC-AUC, TPR@1%FPR, and median time-to-detect.

### 2.3 Outputs & Artifacts
- `outputs/metrics_v3_geolocation_qa.json` (RINEX `IISC`/`IITK` residual budgets, GSD pixel-shift SLA compliance, Stanford Integrity stats)
- `outputs/metrics_v3_env_drift_qa.json` (Environmental/MRV calibration-drift sweep: NIS vs NIS+CUSUM vs Z-score)
- Preserved real-data benchmarks (`real_gnss_imu_ekf_integrity.json`, `metrics_v4_cusum_upgrade.json`, `7.7 kHz` C++17 benchmark)
- Updated SpaceTech/Climate figures in `outputs/` + refreshed `README.md`.

---

## 3. File Map & Verification
- `src/disha/geolocation_qa.py`: RINEX (`IISC00IND`, `IITK00IND`) residual & `CartoDEM 30 m` terrain-projected pixel-shift SLA evaluator + Stanford chart generator.
- `src/disha/env_drift_qa.py`: Disjoint-split environmental/MRV sensor-drift benchmark (step, ramp, flatline, variance faults) comparing `NIS`, `NIS+CUSUM`, and rolling z-score baselines.
- `src/disha/`: Preserve existing EKF, CUSUM, RINEX, and C++17 particle-filter wrappers (`cpp/disha_tercom.cpp`).
- `scripts/eval_geolocation_qa.py`, `scripts/eval_env_drift_qa.py`: Reproducible CLI runners writing deterministic JSON metrics & plots.
- `tests/test_disha.py`, `tests/test_v3_repurpose.py`: Deterministic unit tests for GSD shift projection, CUSUM threshold zero-leakage, clean-signal FPR guardrails, and C++17 parity.
- **Verification Commands:**
  - `cmake --build cpp/build`
  - `pytest -q`
