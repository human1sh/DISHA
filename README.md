# DISHA `v3.0`

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/) [![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C.svg)](https://isocpp.org/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![Case Study](https://img.shields.io/badge/Case%20Study-human1sh.github.io-d4953a.svg)](https://human1sh.github.io/projects/disha/)

[![CI](https://github.com/human1sh/DISHA/actions/workflows/ci.yml/badge.svg)](https://github.com/human1sh/DISHA/actions/workflows/ci.yml)

**Satellite Geolocation Integrity & Environmental Sensor-Drift QA Engine**

Streaming state estimation (`EKF` + `NIS/CUSUM`) and real-time `7.7 kHz` C++17 terrain-referenced filtering for **Earth Observation (EO) L1B→L1C orthorectification QA**, **civil RF-interference monitoring**, and **continuous environmental / Carbon-MRV sensor-drift QA**.

---

## What DISHA v3.0 Solves

1. **Satellite Geolocation & Ephemeris/Clock Integrity QA (`IISC00IND` Bengaluru & `IITK00IND` Kanpur Real RINEX + `CartoDEM 30 m`):**  
   Translates GNSS/ephemeris/clock residuals and terrain elevation uncertainty into ground-projected pixel shifts ($\Delta x_{\text{px}}$ at `1 m / 5 m / 10 m` GSD), L1B→L1C orthorectification SLA pass/fail flags (`1-px` and `3-px`), and **Stanford-style Geolocation Integrity** monitoring (`HGE` vs `HPL` vs `HAL`) before drifted imagery poisons downstream ML pipelines *(directly addressing the `56 m` unmitigated Cartosat-3 RPC shift observed in `VISTAR v2.0`)*.
2. **Continuous Environmental / Carbon-MRV & Survey-Fleet Sensor-Drift QA (`EKF` + `NIS+CUSUM` + `7.7 kHz` C++17 Kernel):**  
   Real-time state estimation and calibration-drift / hardware-fault detection on:
   - **Real `comma2k19` mobile mapping GNSS/IMU telemetry** (`1.713 m` clean EKF RMSE, `0.000` clean FPR), and
   - **Real Indian ground-station meteorological telemetry** (IISc Bengaluru calibration split → held-out IIT Kanpur evaluation split) across step bias, slow calibration ramps, variance inflation, and flatline/stuck-sensor faults.

---

## 1. EO Satellite Geolocation Integrity & Pixel-Shift SLAs (`v3.0`)
*Script:* `scripts/eval_geolocation_qa.py` → `outputs/metrics_v3_geolocation_qa.json`, `outputs/fig7_geolocation_stanford.png`.

### Real Indian IGS/NavIC Reference Station Budgets (DOY 128, 2025 · 2,880 epochs each)
| Station | Mean `C/N₀` | Clean Stream `FPR` | Horiz. `P95` | `1 m` GSD (`P95` / `3-px` SLA) | `5 m` GSD (`P95` / `1-px` SLA) | `10 m` GSD (`P95` / `1-px` SLA) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`IISC00IND` (Bengaluru)** | `39.56 dB-Hz` | **`0.0000`** | `2.48 m` | `2.67 px` (**PASS**) | `0.53 px` (**PASS**) | `0.27 px` (**PASS**) |
| **`IITK00IND` (Kanpur)** | `41.63 dB-Hz` | **`0.0000`** | `2.21 m` | `2.37 px` (**PASS**) | `0.47 px` (**PASS**) | `0.24 px` (**PASS**) |

### Stanford Geolocation Integrity (`HAL = 50 m`, `15°` Off-Nadir, Real Ladakh `CartoDEM 30 m`)
| Telemetry Fault Regime | `CEP50` | `R95` | `P99` | Availability | `MI` | **`HMI`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Step Calibration Offset** | **`6.48 m`** | `36.80 m` | `40.91 m` | **`96.1%`** | `0` | **`0 / 360`** |
| **Gradual Clock/Ephemeris Drift** | **`6.47 m`** | `36.01 m` | `41.50 m` | **`95.0%`** | `5` | **`0 / 360`** |
| **RF Interference Outage** | **`6.31 m`** | `36.80 m` | `40.91 m` | **`96.1%`** | `0` | **`0 / 360`** |

*`HPL = 1.48 × P90_r`; zero hazardously misleading epochs (`0 / 1,080`) across all drift and outage regimes, vs `56.0 m` (`11.2 px` at 5 m GSD) for unmitigated RPC drift.*

---

## 2. Environmental / Carbon-MRV Telemetry Drift-QA (`v3.0`)
*Script:* `scripts/eval_env_drift_qa.py` → `outputs/metrics_v3_env_drift_qa.json`, `outputs/fig8_env_drift_qa.png`.
- **Zero-leakage disjoint station split:** All thresholds calibrated strictly on real **IISc Bengaluru** hourly telemetry (`744 h`, May 2025, `target_fpr = 0.01`) and frozen for held-out evaluation on **IIT Kanpur** (`744 h`, May 2025, 4 channels: temperature, relative humidity, surface pressure, wind speed).
- **Held-out clean guardrail (IIT Kanpur):** `NIS-only FPR = 0.0099`, `Rolling Z-Score FPR = 0.0198`, **`NIS+CUSUM FPR = 0.0536`** *(zero target-station threshold tuning; frozen `0.65 × nis_thresh` reference from Bengaluru)*.

| Sensor Hardware Fault Mode | `NIS Only` AUC | **`DISHA NIS+CUSUM` AUC** | `Rolling Z-Score` AUC | `NIS+CUSUM` TPR | Sensor Attribution | Median Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Step Bias** (`+2.5σ`) | `0.999` | **`0.994`** | `0.496` | **`1.000`** | **`100.0%`** | **`0.0 h`** |
| **Slow Calibration Ramp** (`+3.5σ`) | `0.786` | **`0.801`** | `0.492` | `0.711` | **`100.0%`** | `42.0 h` |
| **Variance Inflation** (`2.2σ` noise) | `0.793` | **`0.995`** | `0.547` | **`0.997`** | **`85.9%`** | **`0.0 h`** |
| **Flatline / Stuck Sensor** | `0.801` | **`0.978`** | `0.468` | **`0.983`** | **`100.0%`** | **`3.0 h`** |

- **Production Streaming Engine (`src/disha/streaming_qa.py`, `scripts/eval_streaming_latency.py`):** Zero-allocation `O(D)` online `StreamingTelemetryQA` (`EKF + NIS + Leaky CUSUM + Flatline + Attribution + HPL`) runs at **`53.0 µs` p50 latency** (`75.8 µs` p95, **`17.64 kHz`** throughput in pure Python).

---

## 3. Preserved Real-Data Benchmarks & C++17 Kernel

### 3a. Real Mobile Mapping GNSS + IMU Replay (`comma2k19`, MIT License)
*Script:* `scripts/eval_real_gnss_imu_ekf.py` → `outputs/real_gnss_imu_ekf_integrity.json`.
- Real raw `u-blox` 10-Hz GNSS (`579` epochs) + 104-Hz IMU (`6,256` samples): clean EKF RMSE **`0.803 m`** (after verifying u-blox Doppler speed column `16.87 m/s`), **`clean_alert_fpr = 0.000`** (`NIS p95 = 0.228`).
- Injected step offsets trigger immediately (`TTA = 0.0 s`, `FPR = 0.000`), while unmitigated slow ramps (`0.5–3.0 m/s`) silently drag velocity (`36.36 m` RMSE)—motivating DISHA's sequential CUSUM layer below.

### 3b. Held-Out Gradual Drift Rescue (`NIS` vs `NIS + CUSUM`, `arunachal_valley`)
*Script:* `scripts/eval_cusum_upgrade.py` → `outputs/metrics_v4_cusum_upgrade.json`.
- Tuned strictly on `ladakh_ridge` (`seeds 0..4`), evaluated on held-out `arunachal_valley` (`10` disjoint seeds `100..109`):
  - At **`2.00 m/s` gradual calibration drift**, `NIS+CUSUM` raises ROC-AUC **`0.385 → 0.969`**, `TPR 0.550 → 0.980`, and cuts RMSE **`3.0×`** (`241.4 m → 81.3 m`, clean FPR tradeoff `0.325`).

### 3c. Civil Aviation & EO Downlink RF Interference Monitoring (`gpsjam.org`, H3-res-4)
| Date | Active Hexes (India) | High-RFI (>10% low-NACp) | Affected / Total Aircraft |
| :--- | :---: | :---: | :---: |
| `2025-01-15` (baseline) | 2,280 | 64 | 838 / 98,166 |
| `2025-05-08` (DOY 128) | 2,322 | 70 | 849 / 108,019 |
| **`2025-05-10` (peak)** | 2,185 | **83** | **1,445 / 106,998** |
| **`2025-11-01`** | 2,675 | **103** | **1,460 / 129,407** |

### 3d. `NavIC` vs `GPS` Canyon Geometry & C++17 `pybind11` Particle-Filter Kernel
- **Real `CartoDEM 30 m` + `BRDM` ephemerides (`31 GPS` + `4 NavIC`):** In `18.2°` Ladakh and `18.3°` Arunachal terrain, `NavIC` improves visibility retention by **`+2.1%` to `+3.2%`** over MEO `GPS` and reduces median `PDOP` by **`−17.6%`** (`2.44 → 2.01` and `2.39 → 1.97`).
- **Closed-loop terrain-referenced recovery (20-seed MC, Ladakh):** Cuts fault-window RMSE from `164.0 ± 21.8 m` (pure IMU) to **`13.5 ± 3.2 m`** (`12.1×` reduction).
- **C++17 `pybind11` kernel (`cpp/disha_tercom.cpp`):** `xorshift64*` + Box-Muller + `O(N)` quantile delivers **`5.5×` speedup** at `N=500` (`11.86 ms`), **`2.9×`** at `N=2,000` (`46.17 ms`, **`7.8 kHz`**), **`2.3×`** at `N=5,000` (`116.05 ms`), with exact likelihood parity `1.554e-14`.

---

## Visual Diagnostics

| EO Geolocation Stanford Integrity & GSD SLAs | Environmental / MRV Sensor-Drift QA |
| :---: | :---: |
| ![Geolocation Stanford QA](outputs/fig7_geolocation_stanford.png) | ![Environmental Drift QA](outputs/fig8_env_drift_qa.png) |

| Real `comma2k19` GNSS+IMU Replay | Held-Out `NIS+CUSUM` Gradual Drift Rescue |
| :---: | :---: |
| ![Real comma2k19 GNSS+IMU Replay](outputs/fig9_comma2k19_real_gnss_imu.png) | ![NIS+CUSUM Gradual Drift Rescue](outputs/fig10_cusum_ramp_rescue.png) |

| Real Civil RFI Monitoring (`gpsjam.org`) | `NavIC` vs `GPS` Canyon Geometry |
| :---: | :---: |
| ![RFI India](outputs/fig1_gpsjam_india.png) | ![NavIC vs GPS canyon](outputs/fig2_navic_vs_gps_canyon.png) |

| Real IGS RINEX `C/N₀` (`IISC` / `IITK`) | Closed-Loop EKF + CartoDEM Recovery |
| :---: | :---: |
| ![RINEX observables](outputs/fig3_rinex_observables.png) | ![EKF terrain recovery](outputs/fig4_ekf_tercom_tracking.png) |

| C++17 Particle-Filter Scaling | Drift ROC/AUC & 20-Seed MC |
| :---: | :---: |
| ![C++17 benchmark](outputs/fig5_cpp_benchmark.png) | ![ROC and 20-seed MC](outputs/fig6_roc_and_mc.png) |

---

## Quickstart

```bash
mkdir -p cpp/build && cd cpp/build
cmake .. -DCMAKE_BUILD_TYPE=Release -Dpybind11_DIR=$(python3 -c "import pybind11; print(pybind11.get_cmake_dir())")
cmake --build . -j4 && cd ../..
pytest -q
python3 scripts/eval_geolocation_qa.py
python3 scripts/eval_env_drift_qa.py
python3 main.py
```
