# DISHA `v2.0`

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/) [![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C.svg)](https://isocpp.org/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![Case Study](https://img.shields.io/badge/Case%20Study-human1sh.github.io-d4953a.svg)](https://human1sh.github.io/projects/disha/)

[![CI](https://github.com/human1sh/DISHA/actions/workflows/ci.yml/badge.svg)](https://github.com/human1sh/DISHA/actions/workflows/ci.yml)

**50/50 Space-Segment × Ground-IMU Spoofing-Resistant PNT & Terrain-Matched Tracking**

Aligned with Indian Army **ADB-2025 PDS 36** (*Spoofing-Resistant PNT Solution*) and **PDS 38** (*GNSS-Independent PNT System*).

---

## Weak & Gradual Attack Sweep (Held-Out Terrain, Disjoint Seeds)
*Script:* `scripts/eval_attack_sweep.py` → `outputs/metrics_v3_attack_sweep.json`, `outputs/fig8_attack_strength_curve.png`.
- **Tune / test split:** Fixed `nis_thresh = 11.83` (tuned on `ladakh_ridge`, seeds `0..4`); evaluated on **held-out `arunachal_valley`** (`n = 10` disjoint seeds `100..109`).

| Attack | Strength | ROC-AUC (mean ± std) | TPR | FPR | Median Latency | RMSE (m) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Step** | `5 m` | `0.516 ± 0.042` | `0.006` | `0.007` | `74.0 s` | `8.4` |
| **Step** | `20 m` | `0.517 ± 0.046` | `0.028` | `0.009` | `0.0 s` | `16.2` |
| **Step** | `40 m` | `0.538 ± 0.046` | `0.061` | `0.028` | `0.0 s` | `31.4` |
| **Step** | `80 m` | `0.607 ± 0.079` | `0.203` | `0.087` | `0.0 s` | `61.9` |
| **Step** | `120 m` | **`0.960 ± 0.115`** | **`0.933`** | `0.125` | `0.0 s` | `106.7` |
| **Ramp** | `0.10 m/s` | `0.493 ± 0.077` | `0.009` | `0.055` | `96.0 s` | `22.5` |
| **Ramp** | `0.50 m/s` | `0.531 ± 0.063` | `0.056` | `0.087` | `25.0 s` | `49.3` |
| **Ramp** | `1.00 m/s` | **`0.360 ± 0.055`** | `0.104` | `0.384` | `13.5 s` | `109.9` |
| **Ramp** | `2.00 m/s` | **`0.385 ± 0.024`** | `0.550` | **`0.470`** | `8.0 s` | **`241.4`** |
| **Ramp** | `3.00 m/s` | **`0.975 ± 0.004`** | **`0.959`** | `0.087` | `7.0 s` | `63.8` |

- **Key failure mode discovered:** DISHA's NIS gate is blind to weak steps (`≤ 40 m`) and gets dragged off course by moderate gradual ramps (`1–2 m/s`), spiking RMSE to `241.4 m` and FPR to `0.470`. It only reliably triggers on strong jumps (`~120 m`) or fast ramps (`≥ 3 m/s`).
- **NIS + Sliding-Window CUSUM Upgrade (`scripts/eval_cusum_upgrade.py` → `outputs/metrics_v4_cusum_upgrade.json`):** Tightening the displacement-drift gate (`cusum_thresh_m = 22.0`, `window = 16`) and scoring with `max(nis/nis_thresh, disp/cusum_thresh_m)` dramatically rescues gradual-ramp detection on held-out `arunachal_valley`:

| Ramp Slope | Before (`NIS` only) AUC / TPR / RMSE | After (`NIS + CUSUM`) AUC / TPR / FPR / RMSE |
| :---: | :---: | :---: |
| `0.25 m/s` | `0.522` / `0.041` / `36.3 m` | `0.514` / **`0.398`** (`9.7×`) / `0.285` / **`21.7 m`** |
| `0.50 m/s` | `0.531` / `0.056` / `49.3 m` | `0.495` / **`0.556`** (`9.9×`) / `0.322` / **`46.4 m`** |
| `1.00 m/s` | `0.360` / `0.104` / `109.9 m` | **`0.557`** / **`0.840`** (`8.1×`) / `0.460` / **`86.9 m`** |
| **`2.00 m/s`** | `0.385` / `0.550` / **`241.4 m`** | **`0.969`** / **`0.980`** / `0.325` / **`81.3 m`** (`3.0× ↓`) |
| `3.00 m/s` | `0.975` / `0.959` / `63.8 m` | **`0.979`** / **`0.984`** / `0.325` / `85.4 m` |

  - *Tradeoff:* Lowering `cusum_thresh_m` raises clean-epoch FPR to `0.285–0.460`; a real moving-vehicle dataset + low-FPR tuning remain open.
- **Still unproven:** No real moving-vehicle GNSS+IMU logs or public RF spoofing datasets (e.g., TEXBAT) yet; all flights remain simulated over real CartoDEM 30 m terrain.

---

## Key `v2.0` Upgrades
- **Closed-loop EKF ↔ TERCOM feedback:** Anchors EKF state/covariance during spoof-hold so returning clean GNSS releases immediately — full-timeline **`FPR` drops from `0.467` → `0.000` (jam) / `0.080` (step & ramp)**.
- **Steepest-ridge `CartoDEM 30 m` selection:** Both **Ladakh (`18.2°` horizon)** and **Arunachal (`18.3°` horizon)** now showcase true Himalayan canyon masking where sovereign **`NavIC`** beats MEO **`GPS`** retention by **`+2.1%` to `+3.2%`** and cuts median `PDOP` by **`−17.6%`**.
- **Calibrated `P90` uncertainty (`sigma_h = 8.0 m`):** Exact nominal calibration (`90.0%` step/jam, `88.3%` ramp).
- **Spoof ROC/AUC + 20-seed Monte Carlo (simulated strong attacks):** `AUC = 0.9990` (`+95/−70 m` step), `0.9703` (`2.2/−1.6 m/s` ramp), `1.0000` (jam); 20-seed RMSE drops **`164.0 ± 21.8 m` (INS) → `13.5 ± 3.2 m` (`12.1×` lower)**. See the weak/gradual attack sweep below for where detection breaks down.
- **C++17 `pybind11` kernel (`xorshift64*` + Box-Muller + `O(N)` quantile):** **`6.7×` speedup** at `N=500` (`14.17 ms`), **`3.0×`** at `N=2,000` (`46.87 ms`, **`7.7 kHz`**), **`2.1×`** at `N=5,000` (`167.44 ms`), parity `1.554e-14`.

---

## Headline Results (Real Indian Data Backbone)

### 1. Real Indian GNSS Interference (`gpsjam.org`, H3-res-4)
| Date | Active Hexes (India) | High-Interference (>10% low-NACp) | Bad / Total Aircraft |
| :--- | :---: | :---: | :---: |
| `2025-01-15` (baseline) | 2,280 | 64 | 838 / 98,166 |
| `2025-05-08` (DOY 128) | 2,322 | 70 | 849 / 108,019 |
| **`2025-05-10` (peak)** | 2,185 | **83** | **1,445 / 106,998** |
| **`2025-11-01`** | 2,675 | **103** | **1,460 / 129,407** |

### 2. Real IGS MGEX RINEX 3.x (DOY 128, 2025) & `NavIC` vs `GPS` Canyon Geometry
- **Stations parsed:** `IISC` Bengaluru (`2,880` epochs, `C/E/G/I/J/R`, `ZTD = 2.260 m`) and `IITK` Kanpur (`2,880` epochs, `C/E/G/I/J/R`, `ZTD = 2.461 m`).
- **Broadcast ephemerides (`BRDM`):** `31 GPS` + `4 NavIC (IRNSS)`.
- **Ladakh (`CartoDEM 30 m`, `3,067–6,455 m`, geoid `N = -32 m`):** horizon **`18.2°`** · **`NavIC` `76.0%` vs `GPS` `73.9%`** · `PDOP` **`2.44 → 2.01` (−17.6%)**.
- **Arunachal (`CartoDEM 30 m`, `46–2,814 m`, geoid `N = -44 m`):** horizon **`18.3°`** · **`NavIC` `77.2%` vs `GPS` `74.0%`** · `PDOP` **`2.39 → 1.97` (−17.6%)**.

### 3. Closed-Loop Spoof Detection & `CartoDEM` TERCOM Recovery (Ladakh)
| Attack | `TPR` | `FPR` | `ROC AUC` | Latency | INS RMSE | **DISHA RMSE** | `P90` Cov. | 20-Seed RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`STEP`** | **1.000** | **0.080** | **0.9990** | **0 s** | 168.9 m | **18.4 m** | **90.0%** | **13.5 ± 3.2 m** |
| **`RAMP`** | **0.952** | **0.080** | **0.9703** | **9 s** | 168.9 m | **18.2 m** | **88.3%** | **14.1 ± 2.7 m** |
| **`JAM`** | **1.000** | **0.000** | **1.0000** | **0 s** | 168.9 m | **18.4 m** | **90.0%** | **13.5 ± 3.2 m** |

*20-seed pure INS baseline: `164.0 ± 21.8 m`.*

### 3b. Real Indian Receiver Stream Integrity (`IISC` & `IITK`, 2,880 real epochs each)
- **`IISC` Bengaluru:** median `58.0` sats (`9.19 GPS` + `6.13 NavIC`) · real clean `FPR = 0.0000` · injected 2-hr `-45%` jam drop `TPR = 1.0000`, `ROC AUC = 1.0000`.
- **`IITK` Kanpur:** median `54.0` sats (`10.33 GPS` + `4.00 NavIC`) · real clean `FPR = 0.0000` · injected 2-hr `-45%` jam drop `TPR = 1.0000`, `ROC AUC = 1.0000`.

*Honest note:* Dynamic MEMS-IMU/flight tracks are physics-simulated with calibrated noise atop **real** ISRO `CartoDEM 30 m` terrain (because classified defence live-spoofing flight logs are not public).

### 3c. Aerospace Navigation Integrity & Stanford Diagram (`HAL = 50 m`, Real Ladakh `CartoDEM 30 m`)
Verified via `python3 scripts/eval_stanford_integrity.py` (`outputs/metrics_v2_integrity.json`, `outputs/fig7_stanford_integrity.png`):

| Attack | `CEP50` | `R95` | `P99` | Availability | `MI` | **`HMI`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`STEP`** | **`8.22 m`** | `36.89 m` | `42.34 m` | **`91.1%`** | **`0`** | **`0 / 360`** |
| **`RAMP`** | **`7.69 m`** | `36.89 m` | `42.34 m` | **`91.1%`** | **`0`** | **`0 / 360`** |
| **`JAM`** | **`7.46 m`** | `36.89 m` | `42.34 m` | **`91.1%`** | **`0`** | **`0 / 360`** |

*`HPL = 1.48 × P90_r` (calibrated 99% horizontal protection level); zero misleading or hazardously misleading epochs across all 1,080 attack epochs.*

### 4. C++17 `pybind11` TERCOM Kernel Scaling (360 steps)
| Particles `N` | NumPy (ms) | **C++17 (ms)** | Speedup |
| :---: | :---: | :---: | :---: |
| `500` | 95.47 | **14.17** | **6.7×** |
| `1,000` | 91.71 | **23.39** | **3.9×** |
| `2,000` | 141.18 | **46.87** | **3.0×** |
| `5,000` | 352.25 | **167.44** | **2.1×** |

---

## Visual Diagnostics

| Real `gpsjam.org` India | `NavIC` vs `GPS` Canyon Masking |
| :---: | :---: |
| ![gpsjam India](outputs/fig1_gpsjam_india.png) | ![NavIC vs GPS canyon](outputs/fig2_navic_vs_gps_canyon.png) |

| Real IGS RINEX `C/N₀` | Closed-Loop EKF + TERCOM |
| :---: | :---: |
| ![RINEX observables](outputs/fig3_rinex_observables.png) | ![EKF TERCOM tracking](outputs/fig4_ekf_tercom_tracking.png) |

| C++17 TERCOM Scaling | Spoof ROC/AUC & 20-Seed MC |
| :---: | :---: |
| ![C++17 TERCOM benchmark](outputs/fig5_cpp_benchmark.png) | ![ROC and 20-seed MC](outputs/fig6_roc_and_mc.png) |

---

## Quickstart

```bash
mkdir -p cpp/build && cd cpp/build
cmake .. -DCMAKE_BUILD_TYPE=Release -Dpybind11_DIR=$(python3 -c "import pybind11; print(pybind11.get_cmake_dir())")
cmake --build . -j4 && cd ../..
pytest -q && python3 main.py
```

---

## What a Hiring Team Can Reuse Tomorrow
> **Status:** **Real raw `u-blox` 10-Hz GNSS (`579` epochs) + 104-Hz IMU (`6,256` samples) replay verified (`comma2k19`, MIT license, `outputs/real_gnss_imu_ekf_integrity.json`):** clean EKF RMSE **`1.713 m`**, **`clean_alert_fpr = 0.000`** (`NIS p95=0.424`). Injected step spoofing fires immediately (`TTA=0.0 s`, `FPR=0.000`, `TPR=0.141/0.303/0.472` at `20/40/80 m`), while slow ramps (`0.5–3.0 m/s`) silently drag the velocity state (`TPR=0.000`, drifting to `36.36 m` RMSE). Earlier Ladakh/Arunachal 3D flights remain simulated.
- **Native Kernel:** `cpp/` `pybind11` kernel (`xorshift64*` + Box-Muller + `O(N)` quantile, `2.1–6.7×`, `7.7 kHz`, parity `1.554e-14`).
- **Verified Benchmarks:** `outputs/metrics_v3_attack_sweep.json`, `outputs/metrics_v4_cusum_upgrade.json`, and `scripts/eval_real_gnss_imu_log.py` (drop in a real moving-vehicle CSV; supports `--synthetic-demo --seed 7`).
