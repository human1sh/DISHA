# Project Specification: DISHA

## 1. Objective & Scope
- **Goal**: Build **DISHA** — a 50/50 space-segment × ground-IMU spoofing-resistant Positioning, Navigation, and Timing (PNT) & terrain-matched tracking engine aligned with **ADB-2025 PDS 36** (*Spoofing-Resistant PNT*) and **PDS 38** (*GNSS-Independent PNT*).
- **Success Criteria**:
  1. Real sovereign Indian data throughout: **ISRO `CartoDEM 30 m`** (Ladakh `N34 E077` & Arunachal `N28 E094`), real **IGS MGEX RINEX** Indian station observations + broadcast nav (`IISC`/`HYDE`), and real **`gpsjam.org`** H3 interference grids over northern India.
  2. Quantified **`NavIC` (GEO/IGSO) vs `GPS` (MEO)** terrain-masked visibility and `PDOP` advantage in Himalayan canyons.
  3. Real-time spoof/jam detection (**step**, **ramp**, and **hard-outage**) via EKF Normalized Innovation Squared (NIS) + cross-constellation consistency with calibrated `P10`/`P50`/`P90` covariance envelopes.
  4. **C++17 (`pybind11`) TERCOM particle-filter kernel** matching real `CartoDEM 30 m` contours with exact Python parity (`max |diff| < 1e-4`) and significant speedup.
- **Non-Goals**: No classified defence data, no deep-learning black-box bloat, no SDR hardware synthesis required. Dynamic IMU/flight tracks over real `CartoDEM` terrain are simulated with calibrated tactical/MEMS noise and explicitly labeled as physics-based evaluation atop real Indian terrain, RINEX observables, and interference logs.

## 2. Architecture & Data Flow
- **Inputs / Data**:
  - `data/cartodem/`: Real ISRO `CartoDEM 30 m` GeoTIFF tiles (`ladakh_ridge` `N34 E077`, `arunachal_valley` `N28 E094`).
  - `data/gpsjam/`: Real `gpsjam.org` daily H3-res-4 CSV grids clipped to India (`6°–38°N, 68°–98°E`).
  - `data/rinex/`: Real Indian IGS/MGEX RINEX 3.x obs + nav files (`IISC` / `HYDE` / `IITK` from BKG).
- **Core Logic / Equations**:
  - **Space Geometry & Visibility**: Keplerian/RINEX satellite azimuth/elevation, `CartoDEM` horizon-angle raycast masking, `PDOP = sqrt(trace((H^T H)^-1))`.
  - **Tropospheric Delay**: Saastamoinen zenith tropospheric delay `ZTD = 0.002277 / (1 - 0.00266 cos(2φ) - 0.00028 h_km) * (P + (1255/T + 0.05) e)`.
  - **Error-State EKF + Spoof Guard**: Constant-velocity/INS 2D+alt state `x = [e, n, ve, vn, z, vz]` with NIS test `d² = r^T S^-1 r > χ²_α`. On trigger, GNSS updates are gated out and `TERCOM` activates.
  - **TERCOM Particle Filter (C++17 + NumPy)**: Systematic-resampling SIR filter of `N` particles propagating inertial displacement + process noise and weighting by radar/baro clearance likelihood `exp(-0.5 * ((h_agl_obs - (z_k - dem(e_k, n_k))) / σ_h)²)` using bilinear `CartoDEM` interpolation.
- **Outputs**:
  - `outputs/disha_metrics.json`: Full reproducible metrics dictionary.
  - `outputs/fig1_gpsjam_india.png`: Real `gpsjam.org` northern-India interference map.
  - `outputs/fig2_navic_vs_gps_canyon.png`: `CartoDEM` terrain-masked `NavIC` vs `GPS` visibility & `PDOP` (Ladakh & Arunachal).
  - `outputs/fig3_rinex_observables.png`: Real Indian IGS station `C/N0`, sat counts, and Saastamoinen ZTD.
  - `outputs/fig4_ekf_tercom_tracking.png`: Spoofed ramp/step/jam trajectory recovery + `P10`/`P50`/`P90` drift bounds.
  - `outputs/fig5_cpp_benchmark.png`: C++17 vs NumPy TERCOM particle-filter latency & scaling.

## 3. File Map & Verification
- `src/disha/data_io.py`: Load `CartoDEM` GeoTIFFs, parse `gpsjam` H3 CSVs, parse RINEX 3.x headers/obs/ephemeris.
- `src/disha/space_physics.py`: Orbit propagation (az/el), horizon masking, `PDOP`, Saastamoinen ZTD, `NavIC` vs `GPS` comparison.
- `src/disha/navigation.py`: Calibrated flight/MEMS-IMU generator, EKF + NIS spoof guard, NumPy `TERCOM` particle filter, evaluation metrics.
- `src/disha/plots.py`: Generate publication-grade dark-theme figures.
- `cpp/disha_tercom.cpp` + `cpp/CMakeLists.txt`: C++17 `pybind11` `TERCOM` particle filter kernel with systematic resampling.
- `main.py`: End-to-end CLI pipeline producing JSON + figures.
- `tests/test_disha.py`: `pytest -q` covering geometry, Saastamoinen ZTD, EKF spoof detection, and C++17/Python parity.
