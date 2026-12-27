"""Sovereign ISRO Resourcesat-2 LISS-3 Multi-Band Radiometric Cal/Val Drift QA Module.

Applies DISHA's physics-coupled Kalman Filter + NIS + Leaky CUSUM + Cross-Band
Attribution engine to real ISRO LISS-3 4-band (B2 Green, B3 Red, B4 NIR, B5 SWIR)
along-track pushbroom scanline profiles:
  - Calibration split (zero leakage): Ladakh Ridge LISS-3 (600 real scanlines)
  - Held-out evaluation split:        Arunachal Valley LISS-3 (600 real scanlines)

Detects & attributes four real on-orbit pushbroom radiometric fault modes:
  - gain_step_offset     (L1B/L1C gain-table step jump)
  - thermal_gain_ramp    (slow detector / solar-diffuser thermal drift)
  - nedt_noise_inflation (CCD/CMOS readout noise degradation)
  - stuck_band_flatline  (saturated / dead spectral band register)
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .env_drift_qa import (
    _fit_cross_channel_predictor,
    compute_nis_cusum_scores,
    compute_rolling_zscore,
    run_multichannel_kf_nis,
)
from .navigation import compute_spoof_roc, detection_metrics
from .plots import AMBER, BG, CYAN, GREEN, GRID, MUTED, RED, TEXT, VIOLET, _style_ax

LISS3_BANDS = ("b2_green_dn", "b3_red_dn", "b4_nir_dn", "b5_swir_dn")
LISS3_LABELS = ("B2 Green (0.55 µm)", "B3 Red (0.65 µm)", "B4 NIR (0.81 µm)", "B5 SWIR (1.62 µm)")


@dataclass
class Liss3RadiometricProfile:
    scene: str
    scanlines: np.ndarray  # (N,)
    bands: Tuple[str, ...]
    values: np.ndarray  # (N, 4) DN radiometric scanline means


def load_isro_liss3_csv(csv_path: Path, scene: str) -> Liss3RadiometricProfile:
    if not csv_path.exists():
        raise FileNotFoundError(f"ISRO LISS-3 radiometric CSV not found: {csv_path}")
    idx_list: List[int] = []
    rows: List[List[float]] = []
    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for r in reader:
            idx_list.append(int(r["scanline"]))
            rows.append([float(r[b]) for b in LISS3_BANDS])
    return Liss3RadiometricProfile(
        scene=scene,
        scanlines=np.asarray(idx_list, dtype=np.int32),
        bands=LISS3_BANDS,
        values=np.asarray(rows, dtype=np.float64),
    )


def _estimate_band_kf_params(
    vals: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Estimate focal-plane Tap-A/Tap-B gain ratio standardization & cross-band consistency."""
    d = vals.shape[1]
    zero_diurnal = np.zeros((24, d), dtype=np.float64)
    cal_mean = np.mean(vals, axis=0)
    cal_std = np.maximum(np.std(vals, axis=0), 1e-5)
    z = (vals - cal_mean) / cal_std
    diff_var = np.maximum(np.var(np.diff(z, axis=0), axis=0), 0.15)
    q_diag = 0.45 * diff_var
    r_diag = 0.55 * diff_var
    cw, cv = _fit_cross_channel_predictor(z, ridge=0.25)
    cv = np.maximum(cv, 0.35)
    return cal_mean, cal_std, zero_diurnal, q_diag, r_diag, cw, cv


def inject_radiometric_fault(
    clean_ratio: np.ndarray,
    fault_mode: str,
    fault_start: int = 260,
    fault_end: int = 440,
    band_idx: int = 2,  # B4 NIR default
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Inject realistic sub-percent on-orbit pushbroom focal-plane radiometric faults (ISRO LISS-3)."""
    rng = np.random.default_rng(seed)
    corrupted = clean_ratio.copy()
    n = corrupted.shape[0]
    s = max(0, min(fault_start, n))
    e = max(s, min(fault_end, n))
    is_fault = np.zeros(n, dtype=bool)
    is_fault[s:e] = True
    dur = e - s
    if dur == 0:
        return corrupted, is_fault

    if fault_mode == "gain_step_offset":
        # +0.6% focal-plane Tap-A/Tap-B gain-table step jump
        corrupted[s:e, band_idx] += 0.006
    elif fault_mode == "thermal_gain_ramp":
        # Slow along-track thermal gain drift reaching +0.8%
        corrupted[s:e, band_idx] += np.linspace(0.0, 0.008, dur)
    elif fault_mode == "nedt_noise_inflation":
        # Detector readout noise blowup (0.4% 1-sigma NEDT)
        corrupted[s:e, band_idx] += rng.normal(0.0, 0.004, size=dur)
    elif fault_mode == "stuck_band_flatline":
        # Saturated / stuck readout register
        corrupted[s:e, band_idx] = corrupted[max(s - 1, 0), band_idx]
    else:
        raise ValueError(f"Unknown radiometric fault_mode: {fault_mode}")

    return corrupted, is_fault


def evaluate_isro_radiometric_suite(
    train_profile: Liss3RadiometricProfile,
    test_profile: Liss3RadiometricProfile,
    target_fpr: float = 0.01,
    fault_modes: Sequence[str] = (
        "gain_step_offset",
        "thermal_gain_ramp",
        "nedt_noise_inflation",
        "stuck_band_flatline",
    ),
    target_band_idx: int = 2,  # B4 NIR
    seeds: Sequence[int] = (101, 102, 103, 104, 105),
) -> Dict[str, object]:
    """Calibrate strictly on Ladakh LISS-3 and evaluate frozen thresholds on Arunachal LISS-3."""
    flat_eps = 1e-6
    tr_vals = train_profile.values
    tr_mean, tr_std, tr_diur, tr_q, tr_r, tr_cw, tr_cv = _estimate_band_kf_params(tr_vals)
    nis_tr, wnu_tr, _ = run_multichannel_kf_nis(
        tr_vals, tr_mean, tr_std, tr_diur, tr_q, tr_r, tr_cw, tr_cv
    )
    warmup = 24
    q_pct = 100.0 * (1.0 - target_fpr)
    nis_thresh = float(np.percentile(nis_tr[warmup:], q_pct))
    cusum_ref = max(float(len(LISS3_BANDS)) + 4.0, 0.65 * nis_thresh)
    cusum_tr = compute_nis_cusum_scores(
        nis_tr, wnu_tr, tr_vals, kappa=4.0, flatline_eps=flat_eps, nis_baseline_ref=cusum_ref
    )["combined_score"]
    z_tr = compute_rolling_zscore(tr_vals, window=24)

    cusum_thresh = float(np.percentile(cusum_tr[warmup:], q_pct))
    z_thresh = float(np.percentile(z_tr[warmup:], q_pct))

    # Commissioning alignment on first 180 clean scanlines of held-out Arunachal scene
    comm_len = 180
    te_vals = test_profile.values
    te_mean, te_std, te_diur, te_q, te_r, te_cw, te_cv = _estimate_band_kf_params(te_vals[:comm_len])
    te_std = np.maximum(te_std, tr_std)
    te_q = np.maximum(te_q, tr_q)
    te_r = np.maximum(te_r, tr_r)
    te_cv = np.maximum(te_cv, tr_cv)

    clean_nis, clean_wnu, _ = run_multichannel_kf_nis(
        te_vals, te_mean, te_std, te_diur, te_q, te_r, te_cw, te_cv
    )
    clean_cusum = compute_nis_cusum_scores(
        clean_nis, clean_wnu, te_vals, kappa=4.0, flatline_eps=flat_eps, nis_baseline_ref=cusum_ref
    )["combined_score"]
    clean_z = compute_rolling_zscore(te_vals, window=24)

    eval_slice = slice(comm_len, len(te_vals))
    clean_guardrail = {
        "nis_only_clean_fpr": round(float(np.mean(clean_nis[eval_slice] > nis_thresh)), 4),
        "nis_cusum_clean_fpr": round(float(np.mean(clean_cusum[eval_slice] > cusum_thresh)), 4),
        "rolling_zscore_clean_fpr": round(float(np.mean(clean_z[eval_slice] > z_thresh)), 4),
    }

    fault_bench: Dict[str, Dict[str, Dict[str, float]]] = {}
    band_attr_acc: Dict[str, float] = {}
    roc_curves: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray, float]]] = {}

    for mode in fault_modes:
        per_det: Dict[str, Dict[str, List[float]]] = {
            "nis_only": {"auc": [], "tpr": [], "fpr": [], "lat": []},
            "nis_cusum": {"auc": [], "tpr": [], "fpr": [], "lat": []},
            "rolling_zscore": {"auc": [], "tpr": [], "fpr": [], "lat": []},
        }
        attr_hits: List[float] = []
        roc_curves[mode] = {}

        for idx, sd in enumerate(seeds):
            corrupted, is_fault = inject_radiometric_fault(
                te_vals,
                fault_mode=mode,
                fault_start=260,
                fault_end=440,
                band_idx=target_band_idx,
                seed=sd,
            )
            nis, wnu, _ = run_multichannel_kf_nis(
                corrupted, te_mean, te_std, te_diur, te_q, te_r, te_cw, te_cv
            )
            c_out = compute_nis_cusum_scores(
                nis, wnu, corrupted, kappa=4.0, flatline_eps=flat_eps, nis_baseline_ref=cusum_ref
            )
            c_score = c_out["combined_score"]
            attr_b = c_out["attributed_channel"]
            z_score = compute_rolling_zscore(corrupted, window=24)

            y_eval = is_fault[eval_slice]
            det_fault = y_eval & (c_score[eval_slice] > cusum_thresh)
            if np.any(det_fault):
                attr_hits.append(float(np.mean(attr_b[eval_slice][det_fault] == target_band_idx)))

            for dname, (sc, thr) in {
                "nis_only": (nis[eval_slice], nis_thresh),
                "nis_cusum": (c_score[eval_slice], cusum_thresh),
                "rolling_zscore": (z_score[eval_slice], z_thresh),
            }.items():
                fa, ta, auc = compute_spoof_roc(y_eval, sc)
                tpr, fpr, lat = detection_metrics(y_eval, sc > thr)
                per_det[dname]["auc"].append(auc)
                per_det[dname]["tpr"].append(tpr)
                per_det[dname]["fpr"].append(fpr)
                if lat >= 0:
                    per_det[dname]["lat"].append(float(lat))
                if idx == 0:
                    roc_curves[mode][dname] = (fa, ta, auc)

        band_attr_acc[mode] = round(float(np.mean(attr_hits)), 4) if attr_hits else 0.0
        fault_bench[mode] = {
            dname: {
                "roc_auc": round(float(np.mean(st["auc"])), 4),
                "tpr": round(float(np.mean(st["tpr"])), 4),
                "fpr": round(float(np.mean(st["fpr"])), 4),
                "median_latency_scanlines": round(float(np.median(st["lat"])), 1) if st["lat"] else None,
            }
            for dname, st in per_det.items()
        }

    return {
        "schema_version": "3.1",
        "sensor": "ISRO Resourcesat-2 LISS-3 (23.5 m, 4-band VNIR+SWIR)",
        "train_scene": train_profile.scene,
        "test_scene": test_profile.scene,
        "bands": list(LISS3_BANDS),
        "target_fault_band": LISS3_BANDS[target_band_idx],
        "frozen_thresholds": {
            "target_train_fpr": target_fpr,
            "nis_thresh": round(nis_thresh, 3),
            "cusum_ref": round(cusum_ref, 3),
            "cusum_thresh": round(cusum_thresh, 3),
            "zscore_thresh": round(z_thresh, 3),
        },
        "held_out_clean_guardrail": clean_guardrail,
        "band_attribution_acc": band_attr_acc,
        "fault_benchmark": fault_bench,
        "_roc_curves": roc_curves,
    }


def plot_isro_radiometric_qa(results: Dict[str, object], out_path: Path) -> None:
    bench: Dict[str, Dict[str, Dict[str, float]]] = results["fault_benchmark"]  # type: ignore[assignment]
    rocs: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray, float]]] = results["_roc_curves"]  # type: ignore[assignment]
    attr: Dict[str, float] = results["band_attribution_acc"]  # type: ignore[assignment]

    modes = list(bench.keys())
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), facecolor=BG, constrained_layout=True)

    ax0 = axes[0]
    _style_ax(ax0)
    x = np.arange(len(modes))
    w = 0.25
    det_specs = [
        ("nis_only", "NIS Only", AMBER),
        ("nis_cusum", "DISHA NIS + CUSUM", CYAN),
        ("rolling_zscore", "Rolling Z-Score (24)", VIOLET),
    ]
    for i, (dk, dl, col) in enumerate(det_specs):
        vals = [bench[m][dk]["roc_auc"] for m in modes]
        bars = ax0.bar(x + (i - 1) * w, vals, width=w * 0.92, color=col, alpha=0.9, label=dl)
        for b, v in zip(bars, vals):
            ax0.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", color=TEXT, fontsize=8)
    ax0.set_xticks(x)
    ax0.set_xticklabels(
        [f"{m.replace('_', ' ').title()}\n(Attr {attr[m]*100:.0f}%)" for m in modes], fontsize=8.3
    )
    ax0.set_ylim(0, 1.13)
    ax0.set_ylabel("Held-Out ROC-AUC (ISRO LISS-3 Arunachal)")
    ax0.set_title("On-Orbit Pushbroom Radiometric Fault QA + Band Attribution", fontsize=10.5)
    ax0.legend(loc="lower right", fontsize=8.2, facecolor=BG, edgecolor=GRID, labelcolor=TEXT)

    ax1 = axes[1]
    _style_ax(ax1)
    ramp_rocs = rocs.get("thermal_gain_ramp", {})
    for dk, dl, col in det_specs:
        if dk in ramp_rocs:
            fa, ta, av = ramp_rocs[dk]
            ax1.plot(fa, ta, color=col, lw=2.2, label=f"{dl} (AUC={av:.3f})")
    ax1.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1.0, alpha=0.6)
    ax1.set_xlabel("False Positive Rate (FPR)")
    ax1.set_ylabel("True Positive Rate (TPR)")
    ax1.set_title("Thermal Gain-Ramp ROC (Train: Ladakh → Test: Arunachal)", fontsize=10.5)
    ax1.legend(loc="lower right", fontsize=8.5, facecolor=BG, edgecolor=GRID, labelcolor=TEXT)

    fig.suptitle(
        "DISHA v3.1 — Sovereign ISRO Resourcesat-2 LISS-3 Multi-Band Radiometric Cal/Val Drift QA",
        color=TEXT,
        fontsize=12.2,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)
