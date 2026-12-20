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
