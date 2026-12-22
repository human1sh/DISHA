"""DISHA Weak & Gradual Attack Strength Sweep with Disjoint Tune/Test Split.

Separates tuning (`ladakh_ridge`, seeds 0..4) from held-out evaluation
(`arunachal_valley`, seeds 100..109) and sweeps attack strength from weak/gradual
to strong for both STEP (5..120 m) and RAMP (0.1..3.0 m/s) spoofing attacks.

Generates:
- outputs/metrics_v3_attack_sweep.json
- outputs/fig8_attack_strength_curve.png
"""
from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.disha.data_io import load_cartodem_patch  # noqa: E402
from src.disha.navigation import (  # noqa: E402
    compute_spoof_roc,
    detection_metrics,
    generate_canyon_flight,
    run_closed_loop_disha,
)


def _eval_attack(
    patch: Any,
    kind: str,
    strength: float,
    seeds: list[int],
    nis_thresh: float = 11.83,
) -> dict[str, Any]:
    aucs, tprs, fprs, lats, rmses = [], [], [], [], []
    for seed in seeds:
        sc = generate_canyon_flight(patch, attack_type="step" if kind == "step" else "ramp", seed=seed)
        s, e_idx = sc.attack_start, sc.attack_end
        dur = np.arange(e_idx - s, dtype=np.float64)
        # Re-synthesize clean GNSS base for controlled strength sweep
        rng = np.random.default_rng(seed + 777)
        gnss_e = sc.true_e + rng.normal(0.0, 5.0, len(sc.true_e))
        gnss_n = sc.true_n + rng.normal(0.0, 5.0, len(sc.true_n))
        if kind == "step":
            gnss_e[s:e_idx] += strength * 0.8
            gnss_n[s:e_idx] -= strength * 0.6
        else:
            gnss_e[s:e_idx] += strength * 0.8 * dur * sc.dt
            gnss_n[s:e_idx] -= strength * 0.6 * dur * sc.dt
        sc.gnss_e = gnss_e
        sc.gnss_n = gnss_n
        sc.gnss_valid[:] = True

        res = run_closed_loop_disha(patch, sc, nis_thresh=nis_thresh, seed=seed)
        score = res["nis"]
        _, _, auc = compute_spoof_roc(sc.is_attacked, score)
        tpr, fpr, lat = detection_metrics(sc.is_attacked, res["alert"])
        err = np.hypot(res["est_e"] - sc.true_e, res["est_n"] - sc.true_n)
        aucs.append(auc)
        tprs.append(tpr)
        fprs.append(fpr)
        lats.append(lat if lat >= 0 else np.nan)
        rmses.append(float(np.sqrt(np.mean(err**2))))

    lat_arr = np.asarray(lats, dtype=np.float64)
    return {
        "strength": strength,
        "auc_mean": round(float(np.mean(aucs)), 4),
        "auc_std": round(float(np.std(aucs)), 4),
        "tpr_mean": round(float(np.mean(tprs)), 4),
        "fpr_mean": round(float(np.mean(fprs)), 4),
        "latency_s_median": round(float(np.nanmedian(lat_arr)), 1) if np.any(np.isfinite(lat_arr)) else None,
        "rmse_m_mean": round(float(np.mean(rmses)), 2),
        "n_seeds": len(seeds),
    }


def main() -> None:
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    patch_tune = load_cartodem_patch(ROOT / "data" / "cartodem" / "ladakh_ridge.tif", name="ladakh_ridge")
    patch_test = load_cartodem_patch(ROOT / "data" / "cartodem" / "arunachal_valley.tif", name="arunachal_valley")

    tune_seeds = [0, 1, 2, 3, 4]
    test_seeds = list(range(100, 110))
    nis_thresh = 11.83

    step_strengths = [5.0, 10.0, 20.0, 40.0, 80.0, 120.0]
    ramp_slopes = [0.1, 0.25, 0.5, 1.0, 2.0, 3.0]

    tune_step = [_eval_attack(patch_tune, "step", s, tune_seeds, nis_thresh) for s in step_strengths]
    test_step = [_eval_attack(patch_test, "step", s, test_seeds, nis_thresh) for s in step_strengths]
    test_ramp = [_eval_attack(patch_test, "ramp", r, test_seeds, nis_thresh) for r in ramp_slopes]

    payload = {
        "split": {
            "tune_patch": "ladakh_ridge",
            "tune_seeds": tune_seeds,
            "test_patch": "arunachal_valley",
            "test_seeds": test_seeds,
            "nis_thresh_fixed": nis_thresh,
        },
        "step_tune_m": tune_step,
        "step_test_m": test_step,
        "ramp_test_mps": test_ramp,
    }
    json_path = out_dir / "metrics_v3_attack_sweep.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Plot detection rate & AUC vs attack strength
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    sx = [r["strength"] for r in test_step]
    axes[0].plot(sx, [r["auc_mean"] for r in test_step], "o-", label="ROC-AUC (test)", color="#2563eb")
    axes[0].plot(sx, [r["tpr_mean"] for r in test_step], "s--", label="TPR @ fixed NIS (test)", color="#dc2626")
    axes[0].axhline(0.5, color="gray", ls=":", lw=1)
    axes[0].set_title("Step Attack: Held-Out Arunachal (n=10 seeds)")
    axes[0].set_xlabel("Step magnitude (m)")
    axes[0].set_ylabel("Score")
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    rx = [r["strength"] for r in test_ramp]
    axes[1].plot(rx, [r["auc_mean"] for r in test_ramp], "o-", label="ROC-AUC (test)", color="#2563eb")
    axes[1].plot(rx, [r["tpr_mean"] for r in test_ramp], "s--", label="TPR @ fixed NIS (test)", color="#dc2626")
    axes[1].axhline(0.5, color="gray", ls=":", lw=1)
    axes[1].set_title("Gradual Ramp Attack: Held-Out Arunachal (n=10 seeds)")
    axes[1].set_xlabel("Ramp drift rate (m/s)")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_dir / "fig8_attack_strength_curve.png")
    plt.close(fig)

    print("=== STEP (held-out arunachal_valley, n=10) ===")
    for r in test_step:
        print(f"  {r['strength']:5.1f} m  | AUC={r['auc_mean']:.3f}±{r['auc_std']:.3f}  TPR={r['tpr_mean']:.3f}  FPR={r['fpr_mean']:.3f}  lat={r['latency_s_median']}s  RMSE={r['rmse_m_mean']:.1f}m")
    print("=== RAMP (held-out arunachal_valley, n=10) ===")
    for r in test_ramp:
        print(f"  {r['strength']:4.2f} m/s | AUC={r['auc_mean']:.3f}±{r['auc_std']:.3f}  TPR={r['tpr_mean']:.3f}  FPR={r['fpr_mean']:.3f}  lat={r['latency_s_median']}s  RMSE={r['rmse_m_mean']:.1f}m")


if __name__ == "__main__":
    main()
