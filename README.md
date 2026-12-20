# DISHA

**50/50 Space-Segment × Ground-IMU Spoofing-Resistant PNT & Terrain-Matched Tracking**

Aligned with Indian Army **ADB-2025 PDS 36** (*Spoofing-Resistant PNT Solution*) and **PDS 38** (*GNSS-Independent PNT System*).

---

## Why DISHA?

Active GNSS jamming and spoofing are routine along contested borders and airspaces. **DISHA** fuses **real sovereign Indian space-segment observables** (`NavIC`/`GPS` broadcast ephemeris, IGS MGEX RINEX 3.x, `gpsjam.org` northern-India interference maps, and **ISRO `CartoDEM 30 m`**) with **high-rate onboard MEMS-IMU + barometric/radar altimetry** inside a real-time spoof guard and **C++17 `pybind11` TERCOM particle filter**.

- **50% Space Segment:** Multi-constellation `NavIC` (GEO/IGSO) vs `GPS` (MEO) orbit propagation, `CartoDEM` horizon-masked visibility & `PDOP`, Saastamoinen zenith tropospheric delay (`ZTD`), and real `gpsjam.org` H3-res-4 interference priors over India.
- **50% Ground / Onboard Segment:** Error-state 2D EKF with **dual spoof guard** (instantaneous NIS χ² test for step/jamming + 12 s windowed GNSS-vs-INS displacement residual for stealth ramp dragging), handing off seamlessly to a **systematic-resampling TERCOM particle filter** matching altimetry against real `CartoDEM 30 m` contours (explicit WGS84 ellipsoid ↔ EGM96 geoid separation).

---

## Headline Results (All Real Indian Data Backbone)

### 1. Real Indian GNSS Interference (`gpsjam.org`, H3-res-4)
| Date | Active Hexes (India) | High-Interference (>10% low-NACp) | Bad / Total Aircraft |
| :--- | :---: | :---: | :---: |
| `2025-01-15` (baseline) | 2,280 | 64 | 838 / 98,166 |
| `2025-05-08` (DOY 128) | 2,322 | 70 | 849 / 108,019 |
| **`2025-05-10` (peak)** | 2,185 | **83** | **1,445 / 106,998** |
| **`2025-11-01`** | 2,675 | **103** | **1,460 / 129,407** |

### 2. Real Indian IGS MGEX RINEX 3.x (2025-05-08, DOY 128) & `NavIC` vs `GPS` Canyon `PDOP`
- **Stations parsed:** `IISC` Bengaluru (`2,880` epochs, all 6 constellations `C/E/G/I/J/R`, Saastamoinen `ZTD = 2.260 m`) and `IITK` Kanpur (`2,880` epochs, all 6 constellations `C/E/G/I/J/R`, `ZTD = 2.461 m`).
- **Broadcast ephemerides (`BRDM`):** `31 GPS` + `4 NavIC (IRNSS)`.
- **Ladakh (`CartoDEM 30 m`, N34° E77°, 3,043–6,249 m, geoid `N = -32 m`):** Mean terrain horizon **`17.4°`** · median `PDOP` improves **`2.30 → 1.91` (−17.0%)** when adding `NavIC`.
- **Arunachal (`CartoDEM 30 m`, N27° E94°, 34–978 m, geoid `N = -44 m`):** Low valley horizon `0.2°` · median `PDOP` improves **`1.54 → 1.32` (−14.3%)**.

### 3. Closed-Loop Spoof Detection & `CartoDEM` TERCOM Recovery (Ladakh, 360 s flight)
| Attack Type | Spoof `TPR` | Latency | Pure INS Attack RMSE | **DISHA Attack RMSE** | Error Drop | `P90` Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`STEP`** (+95 m E, −70 m N) | **1.000** | **0 s** | 168.9 m | **21.9 m** | **−87.0%** | **98.3%** |
| **`RAMP`** (2.7 m/s stealth drag) | **0.952** | **9 s** | 168.9 m | **21.7 m** | **−87.2%** | **97.2%** |
| **`JAM`** (total outage) | **1.000** | **0 s** | 168.9 m | **21.9 m** | **−87.0%** | **98.3%** |

*Honest note:* Dynamic MEMS-IMU/flight tracks are physics-simulated with calibrated noise atop **real** Indian `CartoDEM 30 m` terrain (because classified defence live-spoofing flight logs are not public). In the standalone open-loop EKF test, `FPR` across the full timeline (`0.467`) reflects sustained hold after `attack_end` while pure INS remains offset from returning clean GNSS; closed-loop TERCOM keeps the navigation solution bounded at ~22 m RMSE.

### 4. C++17 `pybind11` TERCOM Particle Filter Kernel
- **Exact numerical parity vs NumPy reference:** `max |w_py - w_cpp| = 1.388 × 10⁻¹⁷` (machine epsilon).
- **`N = 500` particles (360 steps):** `26.44 ms` C++17 vs `69.74 ms` NumPy (**`2.6×`**, `0.07 ms/step`).
- **`N = 2,000` particles (360 steps):** `111.57 ms` C++17 vs `149.78 ms` NumPy (**`1.3×`**, `0.31 ms/step` / `3.2 kHz`).

---

## Visual Diagnostics

| Real `gpsjam.org` India | `NavIC` vs `GPS` Canyon Masking |
| :---: | :---: |
| ![gpsjam India](outputs/fig1_gpsjam_india.png) | ![NavIC vs GPS canyon](outputs/fig2_navic_vs_gps_canyon.png) |

| Real IGS RINEX `C/N₀` | Closed-Loop EKF + TERCOM |
| :---: | :---: |
| ![RINEX observables](outputs/fig3_rinex_observables.png) | ![EKF TERCOM tracking](outputs/fig4_ekf_tercom_tracking.png) |

![C++17 TERCOM benchmark](outputs/fig5_cpp_benchmark.png)

---

## Quickstart

```bash
# 1. Build C++17 pybind11 kernel
mkdir -p cpp/build && cd cpp/build
cmake .. -DCMAKE_BUILD_TYPE=Release -Dpybind11_DIR=$(python3 -c "import pybind11; print(pybind11.get_cmake_dir())")
cmake --build . -j4
cd ../..

# 2. Run tests & end-to-end pipeline (requires data/ assets)
pytest -q
python3 main.py
```

## Data Sources
- **ISRO `CartoDEM 30 m`:** Bhoonidhi (`N34 E077` Ladakh, `N27 E094` Arunachal).
- **`gpsjam.org`:** Daily H3-res-4 ADS-B `NACp` interference grids (`2025-01-15`, `2025-05-08`, `2025-05-10`, `2025-11-01`).
- **IGS MGEX RINEX 3.x:** `IISC00IND` (IISc Bengaluru), `IITK00IND` (IIT Kanpur), and `BRDM00DLR` broadcast nav via BKG (`igs.bkg.bund.de`).

## Structure
- `SPEC.md` — concise system specification
- `src/disha/data_io.py` — `CartoDEM`, `gpsjam` H3, and RINEX 3.x obs/nav loaders
- `src/disha/space_physics.py` — Keplerian propagation, DEM horizon raycast, `PDOP`, Saastamoinen `ZTD`
- `src/disha/navigation.py` — EKF + dual spoof guard, NumPy `TERCOM` reference, evaluation metrics
- `src/disha/plots.py` — publication-grade dark-theme figures
- `cpp/disha_tercom.cpp` — C++17 `pybind11` `TERCOM` particle-filter kernel
- `tests/test_disha.py` — unit tests (physics, spoofing detection, exact C++17 parity)
