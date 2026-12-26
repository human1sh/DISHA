"""Publication-grade dark-theme visual diagnostics for DISHA."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data_io import DemPatch, RinexObsSummary
from .navigation import FlightScenario

BG = "#0b111b"
PANEL = "#111a28"
GRID = "#1f2e45"
TEXT = "#e2ebf5"
MUTED = "#8ba3c2"
CYAN = "#38bdf8"
AMBER = "#f59e0b"
RED = "#f43f5e"
GREEN = "#10b981"
VIOLET = "#a78bfa"


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.7)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color("#273852")
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)


def plot_gpsjam_india(
    gpsjam_by_date: Dict[str, List[Dict[str, float | str]]],
    out_path: Path,
) -> None:
    dates = list(gpsjam_by_date.keys())
    fig, axes = plt.subplots(1, min(len(dates), 3), figsize=(14.5, 4.8), facecolor=BG, constrained_layout=True)
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])

    selected = dates[:3]
    for ax, dt in zip(axes, selected):
        _style_ax(ax)
        rows = gpsjam_by_date[dt]
        if rows:
            lats = np.array([float(r["lat"]) for r in rows])
            lons = np.array([float(r["lon"]) for r in rows])
            fracs = np.array([float(r["frac_bad"]) * 100.0 for r in rows])
            order = np.argsort(fracs)
            sc = ax.scatter(
                lons[order],
                lats[order],
                c=fracs[order],
                cmap="inferno",
                vmin=0.0,
                vmax=35.0,
                s=22,
                alpha=0.88,
                edgecolors="none",
            )
        ax.set_xlim(66, 99)
        ax.set_ylim(6, 38)
        ax.set_aspect(1.0 / np.cos(np.radians(22.0)))
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        n_hi = sum(1 for r in rows if float(r["frac_bad"]) > 0.10)
        ax.set_title(f"{dt}  ·  {n_hi} high-interference hexes (>10%)", fontsize=10.5, pad=8)
        # Mark CartoDEM study regions
        ax.plot(77.5, 34.5, marker="^", color=CYAN, markersize=7, label="Ladakh DEM")
        ax.plot(94.5, 27.5, marker="s", color=GREEN, markersize=6, label="Arunachal DEM")
        if ax is axes[0]:
            ax.legend(loc="lower left", fontsize=7.5, facecolor=BG, edgecolor=GRID, labelcolor=TEXT)

    cbar = fig.colorbar(sc, ax=axes.tolist(), fraction=0.02, pad=0.02)
    cbar.set_label("Aircraft low-NACp fraction (%)", color=TEXT, fontsize=9)
    cbar.ax.tick_params(colors=MUTED, labelsize=8)
    fig.suptitle("Real RF Interference (RFI) Corridors Over India — Civil Aviation & EO Downlinks (gpsjam.org H3-res-4)", color=TEXT, fontsize=12.5, fontweight="bold")
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)


def plot_navic_vs_gps_canyon(
    region_results: Dict[str, Dict],
    out_path: Path,
) -> None:
    regions = list(region_results.keys())
    fig, axes = plt.subplots(2, len(regions), figsize=(12.5, 8.2), facecolor=BG, constrained_layout=True)

    for col, reg in enumerate(regions):
        res = region_results[reg]
        az = np.radians(np.append(res["az_grid"], res["az_grid"][0]))
        hor = np.append(res["horizon_profile"], res["horizon_profile"][0])

        # Top row: Polar horizon mask
        ax_p = fig.add_subplot(2, len(regions), col + 1, projection="polar", facecolor=PANEL)
        axes[0, col].remove()
        ax_p.set_theta_zero_location("N")
        ax_p.set_theta_direction(-1)
        ax_p.plot(az, hor, color=AMBER, lw=2.0, label="Mean horizon mask")
        ax_p.fill_between(az, 0, hor, color=AMBER, alpha=0.20)
        ax_p.axhline(res["gps_mean_el_deg"], color=CYAN, ls="--", lw=1.4, label=f"GPS mean el {res['gps_mean_el_deg']:.1f}°")
        ax_p.axhline(res["navic_mean_el_deg"], color=GREEN, ls="-.", lw=1.4, label=f"NavIC mean el {res['navic_mean_el_deg']:.1f}°")
        ax_p.set_ylim(0, 75)
        ax_p.tick_params(colors=MUTED, labelsize=8)
        ax_p.grid(color=GRID, lw=0.6)
        ax_p.set_title(f"{reg.replace('_', ' ').title()}  ·  mean horizon {res['mean_horizon_deg']:.1f}°", color=TEXT, fontsize=10.5, pad=14)
        ax_p.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=1, fontsize=7.5, facecolor=BG, edgecolor=GRID, labelcolor=TEXT)

        # Bottom row: Retention & PDOP bar comparison
        ax_b = axes[1, col]
        _style_ax(ax_b)
        labels = ["GPS (MEO)\nRetention %", "NavIC (GEO/IGSO)\nRetention %"]
        vals = [res["gps_retention_pct"], res["navic_retention_pct"]]
        bars = ax_b.bar(labels, vals, color=[CYAN, GREEN], width=0.52, edgecolor="none")
        for b, v in zip(bars, vals):
            ax_b.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", color=TEXT, fontsize=10, fontweight="bold")
        ax_b.set_ylim(0, 112)
        ax_b.set_ylabel("Horizon-unmasked visibility (%)")
        ax_b.set_title(
            f"PDOP median: GPS {res['pdop_gps_median']:.2f}  →  GPS+NavIC {res['pdop_combined_median']:.2f}",
            fontsize=9.5,
            pad=8,
        )

    fig.suptitle("NavIC vs GPS Canyon Visibility Across Real ISRO CartoDEM 30 m Terrain", color=TEXT, fontsize=13, fontweight="bold")
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)


def plot_rinex_observables(
    summaries: List[RinexObsSummary],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, len(summaries), figsize=(13.0, 4.5), facecolor=BG, constrained_layout=True)
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])
    cmap = {"G": CYAN, "I": GREEN, "E": VIOLET, "R": AMBER, "C": RED, "J": "#f472b6"}
    names = {"G": "GPS", "I": "NavIC", "E": "Galileo", "R": "GLONASS", "C": "BeiDou", "J": "QZSS"}

    for ax, s in zip(axes, summaries):
        _style_ax(ax)
        for c in s.constellations:
            vals = s.cn0_by_constellation.get(c, [])
            if len(vals) < 10:
                continue
            bins = np.linspace(15, 58, 36)
            ax.hist(
                vals,
                bins=bins,
                density=True,
                histtype="step",
                lw=1.8,
                color=cmap.get(c, TEXT),
                label=f"{names.get(c, c)} (μ={np.mean(vals):.1f} dB-Hz)",
            )
        ax.set_xlabel("Carrier-to-Noise Density C/N₀ (dB-Hz)")
        ax.set_ylabel("Density")
        ax.set_title(f"{s.station} ({s.lat_deg:.2f}°N, {s.lon_deg:.2f}°E)  ·  {s.n_epochs} epochs", fontsize=10.5)
        ax.legend(loc="upper left", fontsize=8, facecolor=BG, edgecolor=GRID, labelcolor=TEXT)

    fig.suptitle("Real Indian IGS MGEX RINEX 3.x Multi-Constellation C/N₀ (2025-05-08 / DOY 128)", color=TEXT, fontsize=12.5, fontweight="bold")
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)


def plot_ekf_tercom_tracking(
    patch: DemPatch,
    sc: FlightScenario,
    ekf_out: Dict[str, np.ndarray],
    tercom_out: Dict[str, np.ndarray],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), facecolor=BG, constrained_layout=True)

    # Panel 1: 2D trajectory over real CartoDEM elevation
    ax0 = axes[0]
    _style_ax(ax0)
    extent = [patch.e_min / 1000.0, patch.e_max / 1000.0, patch.n_min / 1000.0, patch.n_max / 1000.0]
    ax0.imshow(patch.elev, cmap="cividis", origin="upper", extent=extent, alpha=0.72)
    ax0.plot(sc.true_e / 1000.0, sc.true_n / 1000.0, color=GREEN, lw=2.2, label="True trajectory")
    valid = np.isfinite(sc.gnss_e) & np.isfinite(sc.gnss_n)
    ax0.plot(sc.gnss_e[valid] / 1000.0, sc.gnss_n[valid] / 1000.0, color=RED, lw=1.1, ls=":", alpha=0.8, label="Drifted GNSS")
    ax0.plot(tercom_out["est_e"] / 1000.0, tercom_out["est_n"] / 1000.0, color=CYAN, lw=1.8, label="DISHA Terrain-Ref")
    ax0.set_xlabel("East (km)")
    ax0.set_ylabel("North (km)")
    ax0.set_title(f"{patch.name.replace('_', ' ').title()} · {sc.attack_type.upper()} drift", fontsize=10.5)
    ax0.legend(loc="lower left", fontsize=7.5, facecolor=BG, edgecolor=GRID, labelcolor=TEXT)

    # Panel 2: Horizontal error vs time with P50/P90 uncertainty envelope
    t = np.arange(len(sc.true_e))
    err_gnss = np.hypot(sc.gnss_e - sc.true_e, sc.gnss_n - sc.true_n)
    err_ins = np.hypot(
        (sc.true_e[0] + np.cumsum(sc.d_east_ins)) - sc.true_e,
        (sc.true_n[0] + np.cumsum(sc.d_north_ins)) - sc.true_n,
    )
    err_tercom = np.hypot(tercom_out["est_e"] - sc.true_e, tercom_out["est_n"] - sc.true_n)

    ax1 = axes[1]
    _style_ax(ax1)
    ax1.axvspan(sc.attack_start, sc.attack_end, color=RED, alpha=0.12, label="Drift/RFI window")
    ax1.plot(t, err_gnss, color=RED, lw=1.2, alpha=0.75, label="Raw GNSS err")
    ax1.plot(t, err_ins, color=AMBER, lw=1.4, ls="--", label="Pure IMU dead-reckoning")
    ax1.plot(t, err_tercom, color=CYAN, lw=1.8, label="DISHA recovered err")
    ax1.fill_between(t, 0, tercom_out["p90_r"], color=CYAN, alpha=0.18, label="Calibrated P90 bound")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Horizontal Error (m)")
    ax1.set_title("Drift Recovery & Calibrated P90 Bound", fontsize=10.5)
    ax1.legend(loc="upper left", fontsize=7.3, facecolor=BG, edgecolor=GRID, labelcolor=TEXT)

    # Panel 3: EKF NIS drift detector
    ax2 = axes[2]
    _style_ax(ax2)
    nis = np.nan_to_num(ekf_out["nis"], nan=0.0)
    ax2.axvspan(sc.attack_start, sc.attack_end, color=RED, alpha=0.12, label="Fault ground truth")
    ax2.semilogy(t, np.maximum(nis, 1e-2), color=VIOLET, lw=1.4, label="EKF NIS (d²)")
    ax2.axhline(11.83, color=AMBER, ls="--", lw=1.3, label="χ²₉₉.₇₃ threshold (11.83)")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Normalized Innovation Squared (log)")
    ax2.set_title("Real-Time Telemetry Drift Guard (NIS Test)", fontsize=10.5)
    ax2.legend(loc="upper right", fontsize=7.5, facecolor=BG, edgecolor=GRID, labelcolor=TEXT)

    fig.suptitle("DISHA v3.0 Closed-Loop Geolocation QA: EKF Drift Guard + CartoDEM Particle Filter", color=TEXT, fontsize=12.5, fontweight="bold")
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)


def plot_cpp_benchmark(bench_rows: List[Dict[str, float]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), facecolor=BG, constrained_layout=True)
    n_parts = [int(r["n_particles"]) for r in bench_rows]
    py_ms = [r["numpy_ms"] for r in bench_rows]
    cpp_ms = [r["cpp_ms"] for r in bench_rows]
    speedups = [r["speedup"] for r in bench_rows]

    ax0 = axes[0]
    _style_ax(ax0)
    ax0.plot(n_parts, py_ms, "o-", color=AMBER, lw=2.0, label="NumPy reference")
    ax0.plot(n_parts, cpp_ms, "s-", color=CYAN, lw=2.0, label="C++17 pybind11")
    ax0.set_xscale("log")
    ax0.set_yscale("log")
    ax0.set_xlabel("Particle count (N)")
    ax0.set_ylabel("Full 360-step runtime (ms)")
    ax0.set_title("TERCOM Particle-Filter Runtime Scaling", fontsize=10.5)
    ax0.legend(loc="upper left", fontsize=8.5, facecolor=BG, edgecolor=GRID, labelcolor=TEXT)

    ax1 = axes[1]
    _style_ax(ax1)
    bars = ax1.bar([str(n) for n in n_parts], speedups, color=GREEN, width=0.5)
    for b, s in zip(bars, speedups):
        ax1.text(b.get_x() + b.get_width() / 2, s + 0.3, f"{s:.1f}×", ha="center", color=TEXT, fontsize=9.5, fontweight="bold")
    ax1.set_xlabel("Particle count (N)")
    ax1.set_ylabel("Speedup (NumPy / C++17)")
    ax1.set_title("C++17 Edge Acceleration", fontsize=10.5)

    fig.suptitle("DISHA TERCOM Kernel Benchmark (Real CartoDEM 30 m)", color=TEXT, fontsize=12.5, fontweight="bold")
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)


def plot_roc_and_mc(
    roc_data: Dict[str, Dict],
    mc_rmse: Dict[str, List[float]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5), facecolor=BG, constrained_layout=True)

    ax0 = axes[0]
    _style_ax(ax0)
    colors = {"step": CYAN, "ramp": GREEN, "jam": AMBER}
    for atk, info in roc_data.items():
        ax0.plot(info["fpr"], info["tpr"], color=colors.get(atk, TEXT), lw=2.0, label=f"{atk.upper()} (AUC={info['auc']:.4f})")
    ax0.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1.0, alpha=0.6)
    ax0.set_xlabel("False Positive Rate (FPR)")
    ax0.set_ylabel("True Positive Rate (TPR)")
    ax0.set_title("Closed-Loop Calibration-Drift & RFI Detector ROC", fontsize=10.5)
    ax0.legend(loc="lower right", fontsize=8.5, facecolor=BG, edgecolor=GRID, labelcolor=TEXT)

    ax1 = axes[1]
    _style_ax(ax1)
    labels = ["Pure IMU\n(20 seeds)", "DISHA Step\n(20 seeds)", "DISHA Ramp\n(20 seeds)", "DISHA RFI\n(20 seeds)"]
    data = [mc_rmse["ins"], mc_rmse["step"], mc_rmse["ramp"], mc_rmse["jam"]]
    bp = ax1.boxplot(data, tick_labels=labels, patch_artist=True, medianprops=dict(color=TEXT, lw=1.6))
    for patch, col in zip(bp["boxes"], [RED, CYAN, GREEN, AMBER]):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    ax1.set_ylabel("Fault-Window Horizontal RMSE (m)")
    ax1.set_title("20-Seed Monte Carlo Stability (Ladakh CartoDEM)", fontsize=10.5)

    fig.suptitle("DISHA v3.0 Statistical Verification: Calibration-Drift ROC/AUC & Multi-Seed Bounds", color=TEXT, fontsize=12.5, fontweight="bold")
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)
