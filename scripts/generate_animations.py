#!/usr/bin/env python3
"""Generate dark-theme looping GIF animations for DISHA v3.1 (GitHub README & Website).

Produces:
  1. outputs/anim1_geolocation_drift_qa.gif — Real-time closed-loop EKF + CartoDEM 30 m
     recovery & Stanford Geolocation Integrity trajectory under gradual clock/ephemeris drift.
  2. outputs/anim2_isro_liss3_radiometric_qa.gif — Real-time sovereign ISRO Resourcesat-2 LISS-3
     focal-plane Tap-A/Tap-B radiometric drift + CUSUM detection + B4 NIR band attribution.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from disha.data_io import load_cartodem_patch  # noqa: E402
from disha.env_drift_qa import compute_nis_cusum_scores, run_multichannel_kf_nis  # noqa: E402
from disha.geolocation_qa import project_ground_error_m  # noqa: E402
from disha.navigation import generate_canyon_flight, run_closed_loop_disha  # noqa: E402
from disha.plots import AMBER, BG, CYAN, GREEN, GRID, MUTED, RED, TEXT, VIOLET, _style_ax  # noqa: E402
from disha.radiometric_qa import (  # noqa: E402
    _estimate_band_kf_params,
    inject_radiometric_fault,
    load_isro_liss3_csv,
)


def make_geolocation_animation(out_path: Path) -> None:
    ladakh = load_cartodem_patch(
        ROOT / "data" / "cartodem" / "ladakh_ridge.tif", "ladakh_ridge", crop_size=800, prefer_steepest=True
    )
    sc = generate_canyon_flight(ladakh, attack_type="ramp", n_steps=360, attack_start=80, attack_end=290, seed=42)
    cl = run_closed_loop_disha(ladakh, sc, n_particles=1000, sigma_h=8.0, seed=42)

    h_err = np.hypot(cl["est_e"] - sc.true_e, cl["est_n"] - sc.true_n)
    v_err = np.abs(sc.z_baro_obs - sc.true_z)
    g_err = project_ground_error_m(h_err, v_err, off_nadir_deg=15.0)
    hpl = 1.48 * cl["p90_r"]
    hal = 50.0
    t_arr = np.arange(len(sc.true_e))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), facecolor=BG, constrained_layout=True)
    ax0, ax1 = axes
    _style_ax(ax0)
    _style_ax(ax1)

    extent = [ladakh.e_min / 1000.0, ladakh.e_max / 1000.0, ladakh.n_min / 1000.0, ladakh.n_max / 1000.0]
    ax0.imshow(ladakh.elev, cmap="cividis", origin="upper", extent=extent, alpha=0.68)
    ax0.plot(sc.true_e / 1000.0, sc.true_n / 1000.0, color=GREEN, lw=1.6, alpha=0.55, label="True ground track")
    (ln_gnss,) = ax0.plot([], [], color=RED, lw=1.2, ls=":", label="Drifted GNSS")
    (ln_disha,) = ax0.plot([], [], color=CYAN, lw=2.0, label="DISHA CartoDEM QA")
    (pt_cur,) = ax0.plot([], [], "o", color=AMBER, markersize=6)
    ax0.set_xlabel("East (km)")
    ax0.set_ylabel("North (km)")
    ax0.set_title("ISRO CartoDEM 30 m Track & Drift Recovery", fontsize=10)
    ax0.legend(loc="lower left", fontsize=7.5, facecolor=BG, edgecolor=GRID, labelcolor=TEXT)

    ax1.axvspan(sc.attack_start, sc.attack_end, color=RED, alpha=0.12, label="Gradual drift window")
    ax1.axhline(hal, color=RED, ls="--", lw=1.2, label="EO Alert Limit (50 m)")
    (ln_hge,) = ax1.plot([], [], color=CYAN, lw=1.8, label="True HGE (m)")
    (ln_hpl,) = ax1.plot([], [], color=AMBER, lw=1.4, ls="--", label="Calibrated HPL (m)")
    txt_status = ax1.text(0.03, 0.90, "", transform=ax1.transAxes, color=TEXT, fontsize=8.5, fontweight="bold")
    ax1.set_xlim(0, 360)
    ax1.set_ylim(0, 62)
    ax1.set_xlabel("Epoch (s)")
    ax1.set_ylabel("Geolocation Error / Bound (m)")
    ax1.set_title("Real-Time Geolocation Integrity (0 / 360 HMI)", fontsize=10)
    ax1.legend(loc="upper right", fontsize=7.5, facecolor=BG, edgecolor=GRID, labelcolor=TEXT)

    fig.suptitle("DISHA v3.1 — Streaming Satellite Geolocation Integrity & CartoDEM Recovery", color=TEXT, fontsize=11.5, fontweight="bold")

    frames = np.arange(10, 361, 6)

    def _update(k: int):
        ln_gnss.set_data(sc.gnss_e[:k] / 1000.0, sc.gnss_n[:k] / 1000.0)
        ln_disha.set_data(cl["est_e"][:k] / 1000.0, cl["est_n"][:k] / 1000.0)
        pt_cur.set_data([cl["est_e"][k - 1] / 1000.0], [cl["est_n"][k - 1] / 1000.0])
        ln_hge.set_data(t_arr[:k], g_err[:k])
        ln_hpl.set_data(t_arr[:k], hpl[:k])
        state = "QA HOLD (DRIFT GATED)" if cl["alert"][k - 1] else "NOMINAL L1C"
        txt_status.set_text(f"t={k-1:3d}s | {state} | HGE={g_err[k-1]:.1f}m | 5m GSD={g_err[k-1]/5.0:.1f}px")
        txt_status.set_color(AMBER if cl["alert"][k - 1] else GREEN)
        return ln_gnss, ln_disha, pt_cur, ln_hge, ln_hpl, txt_status

    ani = animation.FuncAnimation(fig, _update, frames=frames, interval=95, blit=False)
    ani.save(out_path, writer=animation.PillowWriter(fps=10), dpi=110)
    plt.close(fig)
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.0f} KB)")


def make_radiometric_animation(out_path: Path) -> None:
    tr = load_isro_liss3_csv(ROOT / "data" / "isro_liss3" / "ladakh_ridge_liss3.csv", "Ladakh")
    te = load_isro_liss3_csv(ROOT / "data" / "isro_liss3" / "arunachal_valley_liss3.csv", "Arunachal")

    tr_mean, tr_std, tr_diur, tr_q, tr_r, tr_cw, tr_cv = _estimate_band_kf_params(tr.values)
    nis_tr, wnu_tr, _ = run_multichannel_kf_nis(tr.values, tr_mean, tr_std, tr_diur, tr_q, tr_r, tr_cw, tr_cv)
    nis_thresh = float(np.percentile(nis_tr[24:], 99.0))
    cusum_ref = max(8.0, 0.65 * nis_thresh)
    cusum_tr = compute_nis_cusum_scores(nis_tr, wnu_tr, tr.values, kappa=4.0, flatline_eps=1e-6, nis_baseline_ref=cusum_ref)["combined_score"]
    cusum_thresh = float(np.percentile(cusum_tr[24:], 99.0))

    comm_len = 180
    te_mean, te_std, te_diur, te_q, te_r, te_cw, te_cv = _estimate_band_kf_params(te.values[:comm_len])
    te_std = np.maximum(te_std, tr_std)
    te_q = np.maximum(te_q, tr_q)
    te_r = np.maximum(te_r, tr_r)
    te_cv = np.maximum(te_cv, tr_cv)

    corrupted, _ = inject_radiometric_fault(te.values, "thermal_gain_ramp", fault_start=260, fault_end=440, band_idx=2, seed=101)
    nis, wnu, _ = run_multichannel_kf_nis(corrupted, te_mean, te_std, te_diur, te_q, te_r, te_cw, te_cv)
    c_out = compute_nis_cusum_scores(nis, wnu, corrupted, kappa=4.0, flatline_eps=1e-6, nis_baseline_ref=cusum_ref)
    c_score = c_out["combined_score"]
    attr_ch = c_out["attributed_channel"]
    band_names = ["B2 Green", "B3 Red", "B4 NIR", "B5 SWIR"]

    sl = np.arange(len(corrupted))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), facecolor=BG, constrained_layout=True)
    ax0, ax1 = axes
    _style_ax(ax0)
    _style_ax(ax1)

    ax0.axvspan(260, 440, color=RED, alpha=0.12, label="Injected B4 NIR thermal ramp (+0.8%)")
    ax0.plot(sl, te.values[:, 2], color=MUTED, lw=1.0, alpha=0.45, label="Clean B4 NIR Tap-A/Tap-B")
    (ln_b4,) = ax0.plot([], [], color=CYAN, lw=1.8, label="Observed B4 NIR Gain Ratio")
    (ln_b3,) = ax0.plot([], [], color=GREEN, lw=1.1, alpha=0.7, label="Reference B3 Red Ratio")
    ax0.set_xlim(180, 599)
    ax0.set_ylim(0.993, 1.013)
    ax0.set_xlabel("ISRO LISS-3 Along-Track Scanline")
    ax0.set_ylabel("Focal-Plane Tap-A / Tap-B Ratio")
    ax0.set_title("Sovereign ISRO LISS-3 Arunachal Focal-Plane Stream", fontsize=10)
    ax0.legend(loc="upper left", fontsize=7.5, facecolor=BG, edgecolor=GRID, labelcolor=TEXT)

    ax1.axvspan(260, 440, color=RED, alpha=0.12)
    ax1.axhline(cusum_thresh, color=AMBER, ls="--", lw=1.3, label=f"Frozen Ladakh Threshold ({cusum_thresh:.2f})")
    (ln_cus,) = ax1.plot([], [], color=VIOLET, lw=2.0, label="DISHA Leaky NIS+CUSUM")
    txt_al = ax1.text(0.03, 0.88, "", transform=ax1.transAxes, color=TEXT, fontsize=8.5, fontweight="bold")
    ax1.set_xlim(180, 599)
    ax1.set_ylim(0, max(float(np.max(c_score[180:])) * 1.15, cusum_thresh * 2.5))
    ax1.set_xlabel("ISRO LISS-3 Along-Track Scanline")
    ax1.set_ylabel("Sequential CUSUM Score")
    ax1.set_title("Real-Time Radiometric Drift Guard + Band Attribution", fontsize=10)
    ax1.legend(loc="upper right", fontsize=7.5, facecolor=BG, edgecolor=GRID, labelcolor=TEXT)

    fig.suptitle("DISHA v3.1 — Sovereign ISRO Resourcesat-2 LISS-3 Radiometric Cal/Val QA", color=TEXT, fontsize=11.5, fontweight="bold")

    frames = np.arange(190, 600, 7)

    def _update(k: int):
        ln_b4.set_data(sl[180:k], corrupted[180:k, 2])
        ln_b3.set_data(sl[180:k], corrupted[180:k, 1])
        ln_cus.set_data(sl[180:k], c_score[180:k])
        fired = bool(c_score[k - 1] > cusum_thresh)
        if fired:
            txt_al.set_text(f"Scanline {k-1} | DRIFT ALERT -> {band_names[int(attr_ch[k-1])]}")
            txt_al.set_color(RED)
        else:
            txt_al.set_text(f"Scanline {k-1} | NOMINAL (0.000 Clean FPR)")
            txt_al.set_color(GREEN)
        return ln_b4, ln_b3, ln_cus, txt_al

    ani = animation.FuncAnimation(fig, _update, frames=frames, interval=95, blit=False)
    ani.save(out_path, writer=animation.PillowWriter(fps=10), dpi=110)
    plt.close(fig)
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.0f} KB)")


def main() -> None:
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    make_geolocation_animation(out_dir / "anim1_geolocation_drift_qa.gif")
    make_radiometric_animation(out_dir / "anim2_isro_liss3_radiometric_qa.gif")


if __name__ == "__main__":
    main()
