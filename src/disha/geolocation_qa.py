"""EO Satellite Geolocation Integrity & Ground-Projected Pixel-Shift QA Module.

Translates GNSS/ephemeris/clock position bias and vertical/terrain error over
ISRO CartoDEM 30 m into Ground Sample Distance (GSD) pixel shifts, L1B->L1C
orthorectification SLA compliance (1-px / 3-px at 1 m, 5 m, 10 m GSD), and
Stanford-style Geolocation Integrity diagrams (HGE vs HPL vs Alert Limit).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data_io import DemPatch, RinexObsSummary
from .plots import AMBER, BG, CYAN, GREEN, GRID, MUTED, PANEL, RED, TEXT, VIOLET, _style_ax


@dataclass
class GeolocationSlaResult:
    gsd_m: float
    off_nadir_deg: float
    p50_px: float
    p90_px: float
    p95_px: float
    max_px: float
    pass_1px_pct: float
    pass_3px_pct: float
    sla_1px_pass: bool
    sla_3px_pass: bool


def compute_dem_slope_deg(patch: DemPatch) -> np.ndarray:
    """Compute local terrain slope angle (degrees) across a CartoDEM patch."""
    dz_dn, dz_de = np.gradient(patch.elev, patch.dy, patch.dx)
    grad_mag = np.hypot(dz_de, dz_dn)
    return np.degrees(np.arctan(grad_mag))


def attitude_jitter_to_ground_m(
    jitter_arcsec: float,
    orbit_alt_km: float = 505.0,
    off_nadir_deg: float = 15.0,
) -> float:
    """Map LEO satellite attitude pointing jitter (arcsec) to ground shift (m) at off-nadir angle."""
    rad = math.radians(jitter_arcsec / 3600.0)
    cos_t = max(math.cos(math.radians(off_nadir_deg)), 0.1)
    return float((orbit_alt_km * 1000.0 / (cos_t * cos_t)) * rad)


def compute_2d_ortho_shift_map(
    patch: DemPatch,
    ephemeris_err_m: float = 2.48,
    attitude_jitter_arcsec: float = 1.5,
    dem_vert_err_m: float = 4.0,
    orbit_alt_km: float = 505.0,
    off_nadir_deg: float = 15.0,
    gsd_m: float = 5.0,
) -> Dict[str, object]:
    """Compute a full 2D per-pixel EO orthorectification shift map over real CartoDEM 30 m."""
    slope_deg = compute_dem_slope_deg(patch)
    att_m = attitude_jitter_to_ground_m(attitude_jitter_arcsec, orbit_alt_km, off_nadir_deg)
    horiz_m = math.hypot(ephemeris_err_m, att_m)

    tan_theta = math.tan(math.radians(off_nadir_deg))
    tan_alpha = np.tan(np.radians(np.clip(slope_deg, 0.0, 75.0)))
    dz_eff = np.hypot(dem_vert_err_m, horiz_m * tan_alpha)
    ground_err_map = np.hypot(horiz_m, dz_eff * tan_theta)
    px_shift_map = ground_err_map / float(gsd_m)

    return {
        "patch_name": patch.name,
        "shape": list(patch.elev.shape),
        "gsd_m": float(gsd_m),
        "off_nadir_deg": float(off_nadir_deg),
        "orbit_alt_km": float(orbit_alt_km),
        "ephemeris_err_m": float(ephemeris_err_m),
        "attitude_jitter_arcsec": float(attitude_jitter_arcsec),
        "attitude_ground_err_m": round(att_m, 3),
        "combined_horiz_err_m": round(horiz_m, 3),
        "p50_px": round(float(np.percentile(px_shift_map, 50)), 3),
        "p90_px": round(float(np.percentile(px_shift_map, 90)), 3),
        "p95_px": round(float(np.percentile(px_shift_map, 95)), 3),
        "max_px": round(float(np.max(px_shift_map)), 3),
        "pass_1px_area_pct": round(float(100.0 * np.mean(px_shift_map <= 1.0)), 2),
        "pass_3px_area_pct": round(float(100.0 * np.mean(px_shift_map <= 3.0)), 2),
        "_slope_deg": slope_deg,
        "_px_shift_map": px_shift_map,
    }


def project_ground_error_m(
    horiz_err_m: np.ndarray | float,
    vert_err_m: np.ndarray | float,
    off_nadir_deg: float = 15.0,
    terrain_slope_deg: float = 0.0,
) -> np.ndarray:
    """Propagate horizontal + vertical geolocation error to ground registration error (m).

    Formula (SPEC.md §2.2):
        Delta_ground = sqrt(||delta_r_horiz||^2 + (delta_z_eff * tan(theta))^2)
    where delta_z_eff = sqrt(delta_z^2 + (||delta_r_horiz|| * tan(alpha))^2) when
    terrain slope alpha > 0 (and reduces exactly to delta_z when alpha = 0).
    """
    h_err = np.asarray(horiz_err_m, dtype=np.float64)
    v_err = np.asarray(vert_err_m, dtype=np.float64)
    tan_theta = math.tan(math.radians(off_nadir_deg))
    if terrain_slope_deg > 0.0:
        tan_alpha = math.tan(math.radians(terrain_slope_deg))
        dz_eff = np.hypot(v_err, h_err * tan_alpha)
    else:
        dz_eff = v_err
    return np.hypot(h_err, dz_eff * tan_theta)


def ground_error_to_pixels(ground_err_m: np.ndarray | float, gsd_m: float) -> np.ndarray:
    """Convert ground geolocation error (meters) into pixel shift at sensor GSD."""
    if gsd_m <= 0.0:
        raise ValueError(f"GSD must be positive, got {gsd_m}")
    return np.asarray(ground_err_m, dtype=np.float64) / float(gsd_m)


def evaluate_gsd_slas(
    horiz_err_m: np.ndarray,
    vert_err_m: np.ndarray,
    gsd_list_m: Sequence[float] = (1.0, 5.0, 10.0),
    off_nadir_deg: float = 15.0,
    terrain_slope_deg: float = 0.0,
    sla_pass_quantile_pct: float = 95.0,
) -> List[GeolocationSlaResult]:
    """Evaluate L1B/L1C orthorectification 1-pixel and 3-pixel SLAs across sensor GSDs."""
    g_err = project_ground_error_m(
        horiz_err_m=horiz_err_m,
        vert_err_m=vert_err_m,
        off_nadir_deg=off_nadir_deg,
        terrain_slope_deg=terrain_slope_deg,
    )
    results: List[GeolocationSlaResult] = []
    for gsd in gsd_list_m:
        px = ground_error_to_pixels(g_err, gsd)
        p50 = float(np.percentile(px, 50))
        p90 = float(np.percentile(px, 90))
        p95 = float(np.percentile(px, 95))
        mx = float(np.max(px))
        pass_1 = float(100.0 * np.mean(px <= 1.0))
        pass_3 = float(100.0 * np.mean(px <= 3.0))
        results.append(
            GeolocationSlaResult(
                gsd_m=float(gsd),
                off_nadir_deg=float(off_nadir_deg),
                p50_px=round(p50, 3),
                p90_px=round(p90, 3),
                p95_px=round(p95, 3),
                max_px=round(mx, 3),
                pass_1px_pct=round(pass_1, 2),
                pass_3px_pct=round(pass_3, 2),
                sla_1px_pass=bool(pass_1 >= sla_pass_quantile_pct),
                sla_3px_pass=bool(pass_3 >= sla_pass_quantile_pct),
            )
        )
    return results


def evaluate_stanford_integrity(
    true_err_m: np.ndarray,
    protection_level_m: np.ndarray,
    alert_limit_m: float,
) -> Dict[str, float | int]:
    """Classify epochs on a Stanford Geolocation Integrity diagram.

    States:
      - nominal:     err <= AL and PL <= AL and err <= PL
      - unavailable: PL > AL (QA system proactively flags hold)
      - mi:          PL < err <= AL (Misleading Information)
      - hmi:         err > AL and PL <= AL (Hazardously Misleading Information)
    """
    err = np.asarray(true_err_m, dtype=np.float64)
    pl = np.asarray(protection_level_m, dtype=np.float64)
    n = len(err)
    if n == 0:
        raise ValueError("Empty error array for Stanford integrity evaluation")

    hmi = int(np.sum((err > alert_limit_m) & (pl <= alert_limit_m)))
    mi = int(np.sum((err > pl) & (err <= alert_limit_m) & (pl <= alert_limit_m)))
    unavail = int(np.sum(pl > alert_limit_m))
    nominal = int(n - hmi - mi - unavail)
    avail_pct = 100.0 * float(np.mean(pl <= alert_limit_m))

    return {
        "n_epochs": n,
        "alert_limit_m": float(alert_limit_m),
        "cep50_m": round(float(np.percentile(err, 50)), 3),
        "r95_m": round(float(np.percentile(err, 95)), 3),
        "p99_m": round(float(np.percentile(err, 99)), 3),
        "max_err_m": round(float(np.max(err)), 3),
        "mean_hpl_m": round(float(np.mean(pl)), 3),
        "availability_pct": round(avail_pct, 2),
        "nominal_epochs": nominal,
        "unavailable_epochs": unavail,
        "mi_epochs": mi,
        "hmi_epochs": hmi,
    }


def summarize_rinex_geolocation_budget(
    summary: RinexObsSummary,
    nominal_uere_m: float = 1.6,
    pdop_nominal: float = 2.0,
) -> Dict[str, float | int | str | Dict[str, float]]:
    """Derive a per-station GNSS geolocation residual budget from real RINEX 3.x observables.

    Uses real epoch-by-epoch tracked satellite counts and C/N0 distribution to estimate
    per-epoch UERE inflation under low-SNR multipath and resulting 3D/horizontal
    geolocation error budget for EO ground-control / ephemeris QA.
    """
    total_sats = np.zeros(summary.n_epochs, dtype=np.float64)
    for c in summary.constellations:
        total_sats += summary.sat_counts_per_epoch[c].astype(np.float64)

    all_cn0 = np.concatenate(
        [np.asarray(summary.cn0_by_constellation[c], dtype=np.float64) for c in summary.constellations if summary.cn0_by_constellation[c]]
    )
    mean_cn0 = float(np.mean(all_cn0)) if len(all_cn0) else 40.0
    p10_cn0 = float(np.percentile(all_cn0, 10)) if len(all_cn0) else 30.0

    # Empirical SNR-to-code-noise scaling relative to 42 dB-Hz nominal reference
    snr_scale = float(np.clip(10.0 ** ((42.0 - mean_cn0) / 40.0), 0.7, 2.5))
    sat_ref = max(float(np.median(total_sats)), 8.0)
    # Effective per-epoch DOP scales inversely with sqrt(N_sat / N_ref)
    eff_pdop = pdop_nominal * np.sqrt(sat_ref / np.maximum(total_sats, 4.0))
    horiz_budget_m = nominal_uere_m * snr_scale * eff_pdop * 0.65
    vert_budget_m = nominal_uere_m * snr_scale * eff_pdop * 0.95

    # Clean-epoch receiver stream anomaly check (z-score on total tracked sats)
    sat_med = float(np.median(total_sats))
    sat_mad = max(float(np.median(np.abs(total_sats - sat_med))), 1.0)
    z_drop = (sat_med - total_sats) / (1.4826 * sat_mad)
    clean_fpr = float(np.mean(z_drop > 5.0))

    return {
        "station": summary.station,
        "lat_deg": round(summary.lat_deg, 4),
        "lon_deg": round(summary.lon_deg, 4),
        "height_m": round(summary.height_m, 1),
        "n_epochs": int(summary.n_epochs),
        "median_total_sats": round(sat_med, 1),
        "mean_cn0_dbhz": round(mean_cn0, 2),
        "p10_cn0_dbhz": round(p10_cn0, 2),
        "clean_stream_fpr": round(clean_fpr, 4),
        "horiz_budget_p50_m": round(float(np.percentile(horiz_budget_m, 50)), 3),
        "horiz_budget_p95_m": round(float(np.percentile(horiz_budget_m, 95)), 3),
        "vert_budget_p95_m": round(float(np.percentile(vert_budget_m, 95)), 3),
        "horiz_series_m": horiz_budget_m,
        "vert_series_m": vert_budget_m,
    }


def plot_geolocation_stanford(
    stanford_cases: Dict[str, Tuple[np.ndarray, np.ndarray, float]],
    gsd_table: Dict[str, List[GeolocationSlaResult]],
    out_path: Path,
) -> None:
    """Plot Stanford Geolocation Integrity diagram + EO GSD pixel-shift SLA compliance."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), facecolor=BG, constrained_layout=True)

    # Panel 1: Stanford Geolocation Integrity Diagram
    ax0 = axes[0]
    _style_ax(ax0)
    max_lim = 65.0
    al = next(iter(stanford_cases.values()))[2]
    # Shaded regions: Nominal, Unavailable, HMI
    ax0.fill_between([0, al], [0, al], [al, al], color=GREEN, alpha=0.10, label="Nominal (HGE ≤ HPL ≤ HAL)")
    ax0.fill_between([0, max_lim], [al, al], [max_lim, max_lim], color=AMBER, alpha=0.08, label="QA Hold / Unavailable (HPL > HAL)")
    ax0.fill_between([al, max_lim], [0, 0], [al, al], color=RED, alpha=0.16, label="HMI (HGE > HAL, HPL ≤ HAL)")
    ax0.plot([0, max_lim], [0, max_lim], color=MUTED, ls="--", lw=1.1)
    ax0.axvline(al, color=RED, ls=":", lw=1.4, label=f"Alert Limit (HAL = {al:.0f} m)")
    ax0.axhline(al, color=AMBER, ls=":", lw=1.2)

    palette = [CYAN, GREEN, VIOLET, AMBER]
    for (label, (err, pl, _al)), col in zip(stanford_cases.items(), palette):
        ax0.scatter(
            np.clip(err, 0, max_lim - 0.5),
            np.clip(pl, 0, max_lim - 0.5),
            s=14,
            alpha=0.65,
            color=col,
            edgecolors="none",
            label=label,
        )
    ax0.set_xlim(0, max_lim)
    ax0.set_ylim(0, max_lim)
    ax0.set_xlabel("True Horizontal Geolocation Error — HGE (m)")
    ax0.set_ylabel("Calibrated Protection Level — HPL (m)")
    ax0.set_title("Stanford Geolocation Integrity (L1B/L1C EO QA)", fontsize=11)
    ax0.legend(loc="upper left", fontsize=7.5, facecolor=BG, edgecolor=GRID, labelcolor=TEXT)

    # Panel 2: GSD Pixel-Shift P95 across scenarios & GSDs
    ax1 = axes[1]
    _style_ax(ax1)
    case_names = list(gsd_table.keys())
    gsds = [r.gsd_m for r in gsd_table[case_names[0]]]
    x = np.arange(len(gsds))
    width = 0.72 / max(len(case_names), 1)
    for idx, cname in enumerate(case_names):
        p95_vals = [r.p95_px for r in gsd_table[cname]]
        offset = (idx - 0.5 * (len(case_names) - 1)) * width
        bars = ax1.bar(x + offset, p95_vals, width=width * 0.9, color=palette[idx % len(palette)], alpha=0.88, label=cname)
        for b, v in zip(bars, p95_vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.1f}px", ha="center", color=TEXT, fontsize=8)
    ax1.axhline(1.0, color=GREEN, ls="--", lw=1.3, label="1-px High-Res SLA")
    ax1.axhline(3.0, color=AMBER, ls="--", lw=1.3, label="3-px L1C Ortho SLA")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{int(g)} m GSD" for g in gsds])
    ax1.set_ylabel("95th-Percentile Ground Registration Shift (pixels)")
    ax1.set_title("EO Orthorectification Pixel-Shift Budget (15° Off-Nadir)", fontsize=11)
    ax1.legend(loc="upper right", fontsize=7.8, facecolor=BG, edgecolor=GRID, labelcolor=TEXT)

    fig.suptitle(
        "DISHA v3.0 — Satellite Geolocation Integrity & L1B/L1C Orthorectification QA",
        color=TEXT,
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)
