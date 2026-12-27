"""Space-segment physics: Keplerian orbit propagation, CartoDEM horizon masking, PDOP, and Saastamoinen ZTD."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np

from .data_io import DemPatch, NavEphemeris, WGS84_A, WGS84_E2, sample_dem_bilinear

MU_EARTH = 3.986005e14  # m^3 / s^2
OMEGA_E = 7.2921151467e-5  # rad / s


def geodetic_to_ecef(lat_deg: float, lon_deg: float, h_m: float = 0.0) -> np.ndarray:
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    s, c = math.sin(lat), math.cos(lat)
    n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * s * s)
    return np.array(
        [(n + h_m) * c * math.cos(lon), (n + h_m) * c * math.sin(lon), (n * (1.0 - WGS84_E2) + h_m) * s],
        dtype=np.float64,
    )


def ecef_to_enu_matrix(lat_deg: float, lon_deg: float) -> np.ndarray:
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sl, cl = math.sin(lat), math.cos(lat)
    so, co = math.sin(lon), math.cos(lon)
    return np.array(
        [
            [-so, co, 0.0],
            [-sl * co, -sl * so, cl],
            [cl * co, cl * so, sl],
        ],
        dtype=np.float64,
    )


def propagate_ephemeris_ecef(eph: NavEphemeris, t_sec: float) -> np.ndarray:
    """Propagate GPS/NavIC Keplerian broadcast ephemeris to ECEF coordinates (meters)."""
    a = eph.sqrt_a * eph.sqrt_a
    n0 = math.sqrt(MU_EARTH / (a * a * a))
    n = n0 + eph.dn
    tk = t_sec - eph.toe
    if tk > 302400.0:
        tk -= 604800.0
    elif tk < -302400.0:
        tk += 604800.0

    mk = eph.m0 + n * tk
    ek = mk
    for _ in range(8):
        ek = mk + eph.e * math.sin(ek)

    sin_e, cos_e = math.sin(ek), math.cos(ek)
    vk = math.atan2(math.sqrt(max(1.0 - eph.e * eph.e, 0.0)) * sin_e, cos_e - eph.e)
    uk = vk + eph.omega
    rk = a * (1.0 - eph.e * cos_e)
    ik = eph.i0 + eph.idot * tk
    ok = eph.omega0 + (eph.omega_dot - OMEGA_E) * tk - OMEGA_E * eph.toe

    xp = rk * math.cos(uk)
    yp = rk * math.sin(uk)
    co, so = math.cos(ok), math.sin(ok)
    ci, si = math.cos(ik), math.sin(ik)
    return np.array([xp * co - yp * ci * so, xp * so + yp * ci * co, yp * si], dtype=np.float64)


def satellite_az_el(
    ephs: List[NavEphemeris],
    lat_deg: float,
    lon_deg: float,
    h_m: float,
    t_sec: float,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Return (az_deg, el_deg, sys_list) for all ephemerides at epoch t_sec."""
    rx = geodetic_to_ecef(lat_deg, lon_deg, h_m)
    rot = ecef_to_enu_matrix(lat_deg, lon_deg)
    az_list, el_list, sys_list = [], [], []
    for eph in ephs:
        sv = propagate_ephemeris_ecef(eph, t_sec)
        enu = rot @ (sv - rx)
        e, n, u = enu
        horiz = math.hypot(e, n)
        el = math.degrees(math.atan2(u, horiz))
        az = math.degrees(math.atan2(e, n)) % 360.0
        az_list.append(az)
        el_list.append(el)
        sys_list.append(eph.sys)
    return np.asarray(az_list), np.asarray(el_list), sys_list


def compute_horizon_profile(
    patch: DemPatch,
    obs_e: float,
    obs_n: float,
    obs_h_agl: float = 2.0,
    n_az: int = 72,
    max_range_m: float = 10000.0,
    step_m: float = 60.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Raycast maximum terrain elevation angle (deg) in n_az directions around (obs_e, obs_n)."""
    az_deg = np.linspace(0.0, 360.0, n_az, endpoint=False)
    az_rad = np.radians(az_deg)
    ranges = np.arange(step_m, max_range_m + step_m, step_m)
    z0_arr, _ = sample_dem_bilinear(patch, np.array([obs_e]), np.array([obs_n]))
    z0 = float(z0_arr[0]) + obs_h_agl

    horizon = np.zeros(n_az, dtype=np.float64)
    # Earth curvature + standard refraction (k=0.13) drop term
    k_eff = (1.0 - 0.13) / (2.0 * 6371000.0)
    for k, a in enumerate(az_rad):
        ee = obs_e + ranges * math.sin(a)
        nn = obs_n + ranges * math.cos(a)
        zz, inside = sample_dem_bilinear(patch, ee, nn)
        if not np.any(inside):
            continue
        rr = ranges[inside]
        dz = zz[inside] - z0 - k_eff * rr * rr
        angles = np.degrees(np.arctan2(dz, rr))
        horizon[k] = float(np.max(angles))
    return az_deg, horizon


def compute_pdop(az_deg: np.ndarray, el_deg: np.ndarray) -> float:
    """Compute Position Dilution of Precision (PDOP) from visible satellite azimuth/elevation."""
    if len(az_deg) < 4:
        return float("inf")
    az = np.radians(az_deg)
    el = np.radians(el_deg)
    ce = np.cos(el)
    h = np.column_stack([ce * np.sin(az), ce * np.cos(az), np.sin(el), np.ones_like(el)])
    try:
        q = np.linalg.inv(h.T @ h)
        tr = float(q[0, 0] + q[1, 1] + q[2, 2])
        return math.sqrt(tr) if tr > 0.0 else float("inf")
    except np.linalg.LinAlgError:
        return float("inf")


def saastamoinen_ztd(lat_deg: float, h_m: float, pressure_hpa: float, temp_k: float, rh_frac: float) -> float:
    """Compute Saastamoinen zenith tropospheric delay (ZTD) in meters."""
    h_km = h_m / 1000.0
    tc = temp_k - 273.15
    # Magnus saturation vapor pressure (hPa)
    es = 6.112 * math.exp((17.67 * tc) / (tc + 243.5))
    e = max(rh_frac, 0.0) * es
    denom = 1.0 - 0.00266 * math.cos(2.0 * math.radians(lat_deg)) - 0.00028 * h_km
    return float((0.002277 / denom) * (pressure_hpa + (1255.0 / temp_k + 0.05) * e))


def evaluate_canyon_visibility(
    patch: DemPatch,
    ephs: List[NavEphemeris],
    n_sites: int = 12,
    obs_h_agl: float = 2.0,
    min_open_el_deg: float = 5.0,
    t_samples: int = 12,
) -> Dict[str, float | List[float] | np.ndarray]:
    """Compare NavIC (I) vs GPS (G) canyon visibility and PDOP across valley sites in a real CartoDEM patch."""
    # Pick low-elevation valley sites (between 5th and 35th elevation percentiles) inside patch interior
    nrows, ncols = patch.elev.shape
    margin = int(min(nrows, ncols) * 0.22)
    interior = patch.elev[margin : nrows - margin, margin : ncols - margin]
    q_low, q_high = np.percentile(interior, [5, 35])
    cand_r, cand_c = np.where((interior >= q_low) & (interior <= q_high))
    rng = np.random.default_rng(7)
    pick = rng.choice(len(cand_r), size=min(n_sites, len(cand_r)), replace=False)

    # Use median epoch toe across ephemerides as reference time
    t0 = float(np.median([e.toe for e in ephs]))
    times = t0 + np.linspace(-6 * 3600, 6 * 3600, t_samples)

    navic_vis_pct, gps_vis_pct = [], []
    navic_mean_el, gps_mean_el = [], []
    pdop_gps_only, pdop_combined = [], []
    horizons_all = []
    site_elevs = []

    for idx in pick:
        r = int(cand_r[idx]) + margin
        c = int(cand_c[idx]) + margin
        obs_e = patch.e_min + c * patch.dx
        obs_n = patch.n_max - r * patch.dy
        obs_z = float(patch.elev[r, c])
        site_elevs.append(obs_z)

        az_grid, hor = compute_horizon_profile(patch, obs_e, obs_n, obs_h_agl=obs_h_agl)
        horizons_all.append(hor)

        n_above_i = n_vis_i = 0
        n_above_g = n_vis_g = 0
        for t in times:
            az, el, sys_l = satellite_az_el(ephs, patch.center_lat, patch.center_lon, obs_z + patch.geoid_n_m, float(t))
            hor_at_sv = np.interp(az, np.append(az_grid, 360.0), np.append(hor, hor[0]))
            req_el = np.maximum(hor_at_sv, min_open_el_deg)
            vis = el >= req_el

            gps_open_mask = np.array([s == "G" and e_ >= min_open_el_deg for s, e_ in zip(sys_l, el)])
            nav_open_mask = np.array([s == "I" and e_ >= min_open_el_deg for s, e_ in zip(sys_l, el)])

            n_above_g += int(np.sum(gps_open_mask))
            n_vis_g += int(np.sum(gps_open_mask & vis))
            n_above_i += int(np.sum(nav_open_mask))
            n_vis_i += int(np.sum(nav_open_mask & vis))

            if np.any(gps_open_mask & vis):
                gps_mean_el.extend(el[gps_open_mask & vis].tolist())
            if np.any(nav_open_mask & vis):
                navic_mean_el.extend(el[nav_open_mask & vis].tolist())

            g_vis = np.where(gps_open_mask & vis)[0]
            c_vis = np.where((gps_open_mask | nav_open_mask) & vis)[0]
            pg = compute_pdop(az[g_vis], el[g_vis])
            pc = compute_pdop(az[c_vis], el[c_vis])
            if np.isfinite(pg) and pg < 30.0:
                pdop_gps_only.append(pg)
            if np.isfinite(pc) and pc < 30.0:
                pdop_combined.append(pc)

        gps_vis_pct.append(100.0 * n_vis_g / max(n_above_g, 1))
        navic_vis_pct.append(100.0 * n_vis_i / max(n_above_i, 1))

    mean_hor = np.mean(np.vstack(horizons_all), axis=0)
    return {
        "n_sites": len(pick),
        "mean_site_elev_m": float(np.mean(site_elevs)),
        "mean_horizon_deg": float(np.mean(mean_hor)),
        "p90_horizon_deg": float(np.percentile(mean_hor, 90)),
        "gps_retention_pct": float(np.mean(gps_vis_pct)),
        "navic_retention_pct": float(np.mean(navic_vis_pct)),
        "gps_mean_el_deg": float(np.mean(gps_mean_el)) if gps_mean_el else 0.0,
        "navic_mean_el_deg": float(np.mean(navic_mean_el)) if navic_mean_el else 0.0,
        "pdop_gps_median": float(np.median(pdop_gps_only)) if pdop_gps_only else float("inf"),
        "pdop_combined_median": float(np.median(pdop_combined)) if pdop_combined else float("inf"),
        "gps_loss_pct": float(100.0 - np.mean(gps_vis_pct)),
        "navic_loss_pct": float(100.0 - np.mean(navic_vis_pct)),
        "horizon_profile": mean_hor,
        "az_grid": az_grid,
    }


GPS_F1_HZ = 1575.42e6
GPS_F2_HZ = 1227.60e6
IONO_K_FACTOR = 40.3e16  # m^3 / (s^2 * TECU), 1 TECU = 1e16 el/m^2
IONO_SHELL_H_M = 350000.0


def extract_rinex3_ionosphere_tec(
    rinex_path,
    station: str,
    step_epochs: int = 10,
    max_epochs: int = 2880,
    night_vtec_floor_tecu: float = 8.0,
) -> Dict[str, object]:
    """Extract observation-domain dual-frequency (C1C/C2W) ionospheric delay & VTEC from real RINEX 3.x.

    Computes geometry-free pseudorange combination:
        I1 = (f2^2 / (f1^2 - f2^2)) * (P2 - P1)
        STEC = (f1^2 / 40.3e16) * I1
    and aggregates per-epoch median slant/vertical TEC (with relative DCB offset referenced
    to the pre-dawn local minimum floor) to expose real diurnal Indian ionospheric delay.
    """
    from pathlib import Path
    from .data_io import _open_text_auto, ecef_to_geodetic

    p = Path(rinex_path)
    approx_xyz = (0.0, 0.0, 0.0)
    g_codes: List[str] = []
    last_sys = None
    in_header = True

    c1_idx = c2_idx = -1
    epoch_hours: List[float] = []
    epoch_stec_raw: List[float] = []
    epoch_n_pairs: List[int] = []

    cur_hour: float | None = None
    cur_diffs: List[float] = []
    ep_count = 0

    gamma = (GPS_F2_HZ**2) / (GPS_F1_HZ**2 - GPS_F2_HZ**2)
    m_to_tecu = (GPS_F1_HZ**2) / IONO_K_FACTOR

    with _open_text_auto(p) as fh:
        for line in fh:
            if in_header:
                label = line[60:80].strip()
                if label == "APPROX POSITION XYZ":
                    parts = line[:60].split()
                    if len(parts) >= 3:
                        approx_xyz = (float(parts[0]), float(parts[1]), float(parts[2]))
                elif label == "SYS / # / OBS TYPES":
                    sc = line[0].strip()
                    if sc:
                        last_sys = sc
                    if last_sys == "G":
                        g_codes.extend(line[7:60].split())
                elif label == "END OF HEADER":
                    in_header = False
                    c1_idx = g_codes.index("C1C") if "C1C" in g_codes else -1
                    c2_idx = g_codes.index("C2W") if "C2W" in g_codes else -1
                continue

            if c1_idx < 0 or c2_idx < 0:
                break

            if line.startswith(">"):
                if cur_hour is not None and cur_diffs:
                    med_p2_p1 = float(np.median(cur_diffs))
                    i1_m = gamma * med_p2_p1
                    epoch_hours.append(cur_hour)
                    epoch_stec_raw.append(i1_m * m_to_tecu)
                    epoch_n_pairs.append(len(cur_diffs))
                cur_diffs = []
                ep_count += 1
                if ep_count > max_epochs:
                    break
                if (ep_count - 1) % step_epochs != 0:
                    cur_hour = None
                    continue
                parts = line[1:].split()
                if len(parts) >= 6:
                    hh, mm, ss = int(parts[3]), int(parts[4]), float(parts[5])
                    cur_hour = hh + mm / 60.0 + ss / 3600.0
                continue

            if cur_hour is None or not line.startswith("G"):
                continue

            s1 = 3 + c1_idx * 16
            s2 = 3 + c2_idx * 16
            raw1 = line[s1 : s1 + 14].strip() if len(line) > s1 else ""
            raw2 = line[s2 : s2 + 14].strip() if len(line) > s2 else ""
            if raw1 and raw2:
                try:
                    p1, p2 = float(raw1), float(raw2)
                    diff = p2 - p1
                    if -25.0 <= diff <= 60.0:
                        cur_diffs.append(diff)
                except ValueError:
                    pass

    if cur_hour is not None and cur_diffs:
        med_p2_p1 = float(np.median(cur_diffs))
        epoch_hours.append(cur_hour)
        epoch_stec_raw.append(gamma * med_p2_p1 * m_to_tecu)
        epoch_n_pairs.append(len(cur_diffs))

    lat, lon, h = ecef_to_geodetic(*approx_xyz) if any(approx_xyz) else (0.0, 0.0, 0.0)
    hrs = np.asarray(epoch_hours, dtype=np.float64)
    stec_raw = np.asarray(epoch_stec_raw, dtype=np.float64)

    # Thin-shell mean mapping factor (~1.42 for median GPS elevation ~40 deg)
    # Remove receiver+satellite DCB constant bias by anchoring pre-dawn 5th-percentile to night_vtec_floor_tecu
    mean_obliquity = 1.42
    vtec_uncal = stec_raw / mean_obliquity
    if len(vtec_uncal) > 0:
        dcb_offset = float(np.percentile(vtec_uncal, 5)) - night_vtec_floor_tecu
        vtec = np.maximum(vtec_uncal - dcb_offset, 1.0)
    else:
        dcb_offset = 0.0
        vtec = vtec_uncal

    # Corresponding L1 zenith ionospheric range delay (m): 0.1624 m per TECU at L1
    l1_delay_m = vtec / m_to_tecu
    ztd_m = saastamoinen_ztd(
        lat, h, 1013.25 * (1.0 - 2.25577e-5 * h) ** 5.25588, 298.15, 0.55
    )

    return {
        "station": station,
        "lat_deg": round(lat, 4),
        "lon_deg": round(lon, 4),
        "height_m": round(h, 1),
        "n_sampled_epochs": int(len(hrs)),
        "mean_dual_freq_sats": round(float(np.mean(epoch_n_pairs)), 2) if epoch_n_pairs else 0.0,
        "vtec_min_tecu": round(float(np.min(vtec)), 2) if len(vtec) else 0.0,
        "vtec_median_tecu": round(float(np.median(vtec)), 2) if len(vtec) else 0.0,
        "vtec_peak_tecu": round(float(np.max(vtec)), 2) if len(vtec) else 0.0,
        "vtec_peak_utc_hr": round(float(hrs[int(np.argmax(vtec))]), 2) if len(vtec) else 0.0,
        "l1_iono_delay_peak_m": round(float(np.max(l1_delay_m)), 3) if len(l1_delay_m) else 0.0,
        "saastamoinen_ztd_m": round(ztd_m, 4),
        "dcb_offset_removed_tecu": round(dcb_offset, 2),
        "_hours_utc": hrs,
        "_vtec_tecu": vtec,
        "_l1_delay_m": l1_delay_m,
    }
