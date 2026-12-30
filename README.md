# DISHA `v3.1`

[![CI](https://github.com/human1sh/DISHA/actions/workflows/ci.yml/badge.svg)](https://github.com/human1sh/DISHA/actions/workflows/ci.yml)

**Sovereign ISRO Satellite Geolocation, Radiometric Cal/Val & Atmospheric Integrity QA Engine**

A physics-grounded EO ground-segment QA suite built on **100% sovereign Indian / ISRO datasets** (`CartoDEM 30 m`, `Resourcesat-2 LISS-3` 4-band VNIR+SWIR, `IISC00IND`/`IITK00IND` RINEX + `NavIC`, and civil `gpsjam.org` RFI corridors) — combining **2D per-pixel orthorectification & attitude-jitter maps**, **observation-domain dual-frequency ionospheric TEC & tropospheric ZTD**, **multi-band focal-plane radiometric drift QA (`0.000` clean FPR, `80–100%` band attribution)**, **Stanford Geolocation Integrity (`0 / 1,080` HMI)**, a **`53 µs` (`17.6 kHz`) streaming QA engine**, and a **`7.8 kHz` C++17 `pybind11` kernel**.

---

## Live Animations (Real ISRO `CartoDEM 30 m` & `Resourcesat-2 LISS-3`)

| Streaming Geolocation Integrity & `CartoDEM 30 m` Recovery | Sovereign ISRO `LISS-3` Focal-Plane Radiometric Drift + Band Attribution |
| :---: | :---: |
| ![Streaming Geolocation QA Animation](outputs/anim1_geolocation_drift_qa.gif) | ![ISRO LISS-3 Radiometric QA Animation](outputs/anim2_isro_liss3_radiometric_qa.gif) |

---

## Part A — Sovereign ISRO EO Ground-Segment Cal/Val, Orthorectification & Atmospheric QA

### 1. Sovereign ISRO `Resourcesat-2 LISS-3` Radiometric Cal/Val Drift QA (`v3.1`)
*Script:* `scripts/eval_radiometric_qa.py` → `outputs/metrics_v31_radiometric_qa.json`, `outputs/fig13_isro_liss3_radiometric_qa.png`.
- **Physics:** Monitors real focal-plane **Tap-A vs Tap-B differential gain ratios** across 4 spectral bands (`B2 Green`, `B3 Red`, `B4 NIR`, `B5 SWIR`) extracted from real `7443×7633×4` Ladakh Ridge and `7149×7713×4` Arunachal Valley ISRO `LISS-3` scenes (`0.1%` nominal stability, landcover cancelled).
- **Zero-leakage split:** Thresholds calibrated strictly on **Ladakh `LISS-3`** (`600` scanlines, `target_fpr = 0.01`) and frozen for held-out **Arunachal `LISS-3`** (`600` scanlines) → **`0.0000` clean FPR**.

| On-Orbit Focal-Plane Fault (`B4 NIR`) | `NIS Only` AUC | **`DISHA NIS+CUSUM` AUC** | `Rolling Z-Score` AUC | Held-Out FPR | **Exact Band Attribution** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gain-Table Step (`+0.6%`)** | `0.917` | **`0.902`** | `0.521` | **`0.000`** | **`95.9%`** |
| **Thermal Gain Ramp (`+0.8%`)** | `0.801` | **`0.820`** | `0.516` | **`0.004`** | **`94.9%`** |
| **NEDT Noise Inflation (`0.4%`)** | `0.801` | **`0.896`** | `0.543` | **`0.001`** | **`80.3%`** |
| **Stuck / Saturated Band** | `0.497` | **`0.994`** | `0.435` | **`0.000`** | **`100.0%`** |

---

### 2. 2D Per-Pixel `CartoDEM 30 m` Orthorectification & Attitude-Jitter Maps (`v3.1`)
*Scripts:* `scripts/eval_ortho_pixel_shift_map.py`, `scripts/eval_geolocation_qa.py` → `outputs/metrics_v31_ortho_map.json`, `outputs/fig11_ortho_pixel_shift_map.png`, `outputs/fig7_geolocation_stanford.png`.
- Propagates real `IISC00IND` ephemeris budget (`2.48 m` P95), LEO `505 km` attitude pointing jitter (`1.5 arcsec` → `3.94 m` @ `15°` off-nadir), and `CartoDEM 30 m` slope parallax across **640,000 real pixels per region**:

| Region (`ISRO CartoDEM 30 m`) | Mean / `P90` Slope | `5 m` GSD (`P50` / `P95`) | `5 m` `1-px` / `3-px` Area SLA | `1 m` GSD `P95` |
| :--- | :---: | :---: | :---: | :---: |
| **Ladakh Ridge (`3,067–6,455 m`)** | `26.2°` / `44.0°` | `0.97 px` / `0.99 px` | **`96.3%`** / **`100.0%`** | `4.97 px` |
| **Arunachal Valley (`46–2,814 m`)** | `28.5°` / `43.2°` | `0.97 px` / `0.99 px` | **`97.6%`** / **`100.0%`** | `4.95 px` |

- **Stanford Geolocation Integrity (`HAL = 50 m`, `15°` off-nadir):** **`0 / 1,080` HMI** across step offset (`CEP50 6.48 m`, `96.1%` avail), gradual drift (`CEP50 6.47 m`, `95.0%` avail), and RFI outage (`CEP50 6.31 m`, `96.1%` avail) — vs `56.0 m` (`11.2 px` @ 5 m GSD) unmitigated Cartosat-3 RPC error (`VISTAR v1.x` archive).

---

### 3. Observation-Domain Indian Ionospheric TEC & Tropospheric ZTD (`v3.1`)
*Script:* `scripts/eval_rinex_atmosphere.py` → `outputs/metrics_v31_rinex_atmosphere.json`, `outputs/fig12_rinex_ionosphere_tec.png`.
- Extracted directly from raw dual-frequency (`C1C`/`C2W`) pseudoranges in real Indian IGS/NavIC RINEX 3.x logs (DOY 128, 2025):

| Indian Reference Station | Dual-Freq Sats | Diurnal VTEC Range | Peak Solar Time (IST) | Peak L1 Iono Delay | Saastamoinen ZTD |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`IISC00IND` (Bengaluru, `13.02°N`)** | `8.16` | `1.7 – 95.2 TECU` | `15:30 IST` (`10:00 UTC`) | **`15.46 m`** | **`2.260 m`** |
| **`IITK00IND` (Kanpur, `26.52°N`)** | `10.05` | `1.8 – 93.0 TECU` | `13:50 IST` (`08:20 UTC`) | **`15.10 m`** | **`2.461 m`** |

---

## Part B — Streaming Telemetry QA Engine & Cross-Domain PNT / EKF Validation

- **In-Situ Cal/Val Telemetry Drift-QA (`scripts/eval_env_drift_qa.py`, Bengaluru → Kanpur, 744 h each):** Frozen `0.65 × nis_thresh` reference yields **`0.0536` held-out clean CUSUM FPR** (`0.0099` NIS-only), ROC-AUC **`0.994`** (step), **`0.801`** (slow ramp), **`0.995`** (variance), **`0.978`** (flatline) vs `0.468–0.548` Rolling Z-Score, with **`85.9%–100%`** per-channel attribution.
- **Production Streaming Engine (`src/disha/streaming_qa.py`, `scripts/eval_streaming_latency.py`):** Zero-allocation `O(D)` online `StreamingTelemetryQA` runs at **`53.0 µs` p50 latency** (`75.8 µs` p95, **`17.64 kHz`** throughput in pure Python).
- **C++17 `pybind11` Kernel (`cpp/disha_tercom.cpp`):** **`5.5×` speedup** @ `N=500` (`11.86 ms`), **`2.9×`** @ `N=2,000` (`46.17 ms`, **`7.8 kHz`**), **`1.554e-14`** exact parity.
- **Cross-Domain PNT / EKF Validation (Same Engine Applied to Navigation Telemetry):** Real `comma2k19` 10-Hz GNSS + 104-Hz IMU (`0.803 m` clean EKF RMSE, `0.000` FPR); held-out `arunachal_valley` `NIS+CUSUM` ramp rescue (`AUC 0.385 → 0.969`, `3.0×` RMSE cut); `NavIC` canyon advantage (`+2.1%` to `+3.2%` visibility, `−17.6%` PDOP); civil `gpsjam.org` RFI monitoring (`64 → 103` high-RFI hexes over India).

---

## Complete Visual Gallery (13 Figures)

| Sovereign ISRO `LISS-3` Radiometric Drift QA (`v3.1`) | 2D `CartoDEM 30 m` Orthorectification Shift Maps (`v3.1`) |
| :---: | :---: |
| ![ISRO LISS-3 Radiometric QA](outputs/fig13_isro_liss3_radiometric_qa.png) | ![2D CartoDEM Ortho Shift Maps](outputs/fig11_ortho_pixel_shift_map.png) |

| Real Dual-Freq RINEX Ionospheric VTEC & ZTD (`v3.1`) | EO Stanford Geolocation Integrity & GSD SLAs |
| :---: | :---: |
| ![RINEX Ionospheric VTEC](outputs/fig12_rinex_ionosphere_tec.png) | ![Geolocation Stanford QA](outputs/fig7_geolocation_stanford.png) |

| In-Situ Cal/Val Sensor-Drift QA (Bengaluru → Kanpur) | Real `comma2k19` GNSS+IMU Replay (`0.803 m` RMSE) |
| :---: | :---: |
| ![Environmental Drift QA](outputs/fig8_env_drift_qa.png) | ![Real comma2k19 GNSS+IMU Replay](outputs/fig9_comma2k19_real_gnss_imu.png) |

| Held-Out `NIS+CUSUM` Gradual Drift Rescue | Closed-Loop EKF + `CartoDEM 30 m` Recovery |
| :---: | :---: |
| ![NIS+CUSUM Gradual Drift Rescue](outputs/fig10_cusum_ramp_rescue.png) | ![EKF terrain recovery](outputs/fig4_ekf_tercom_tracking.png) |

| Real Civil RFI Monitoring (`gpsjam.org`) | `NavIC` vs `GPS` Himalayan Canyon Geometry |
| :---: | :---: |
| ![RFI India](outputs/fig1_gpsjam_india.png) | ![NavIC vs GPS canyon](outputs/fig2_navic_vs_gps_canyon.png) |

| Real Indian IGS RINEX `C/N₀` (`IISC` / `IITK`) | C++17 Particle-Filter Scaling (`7.8 kHz`) |
| :---: | :---: |
| ![RINEX observables](outputs/fig3_rinex_observables.png) | ![C++17 benchmark](outputs/fig5_cpp_benchmark.png) |

| Calibration-Drift ROC/AUC & 20-Seed Monte Carlo (`12.1×` RMSE Cut) |
| :---: |
| ![ROC and 20-seed MC](outputs/fig6_roc_and_mc.png) |

---

## Quickstart & Verification

```bash
mkdir -p cpp/build && cd cpp/build
cmake .. -DCMAKE_BUILD_TYPE=Release -Dpybind11_DIR=$(python3 -c "import pybind11; print(pybind11.get_cmake_dir())")
cmake --build . -j4 && cd ../..
pytest -q
python3 scripts/eval_radiometric_qa.py
python3 scripts/eval_ortho_pixel_shift_map.py
python3 scripts/eval_rinex_atmosphere.py
python3 scripts/eval_geolocation_qa.py
python3 scripts/eval_env_drift_qa.py
python3 scripts/eval_streaming_latency.py
python3 scripts/generate_animations.py
```
