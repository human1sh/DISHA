"""DISHA Dual-Metric (NIS + Sliding-Window CUSUM) Upgrade Benchmark.

Compares on held-out arunachal_valley (n=10 disjoint seeds 100..109):
  - Before: instantaneous NIS score only (nis_thresh = 11.83)
  - After:  combined NIS + sliding-window displacement drift score
            max(nis / nis_thresh, disp / cusum_thresh_m)
            tuned strictly on ladakh_ridge (seeds 0..4).

Saves: outputs/metrics_v4_cusum_upgrade.json
"""
from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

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


def _eval(patch: Any, kind: str, strength: float, seeds: list[int], mode: str, nis_t: float, cus_t: float, win: int) -> dict[str, Any]:
    aucs, tprs, fprs, rmses = [], [], [], []
    for seed in seeds:
        sc = generate_canyon_flight(patch, attack_type="step" if kind == "step" else "ramp", seed=seed)
        s, e_idx = sc.attack_start, sc.attack_end
        dur = np.arange(e_idx - s, dtype=np.float64)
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

        res = run_closed_loop_disha(patch, sc, nis_thresh=nis_t, cusum_thresh_m=cus_t, window=win, seed=seed)
        if mode == "nis_only":
            score = res["nis"] / nis_t
        else:
            # Combined normalized NIS + sliding-window displacement drift score
            disp = res["disp"] if "disp" in res else np.zeros_like(res["nis"])
            score = np.maximum(res["nis"] / nis_t, disp / cus_t)
        _, _, auc = compute_spoof_roc(sc.is_attacked, score)
        tpr, fpr, _ = detection_metrics(sc.is_attacked, res["alert"])
        err = np.hypot(res["est_e"] - sc.true_e, res["est_n"] - sc.true_n)
        aucs.append(auc); tprs.append(tpr); fprs.append(fpr)
        rmses.append(float(np.sqrt(np.mean(err**2))))
    return {
        "strength": strength,
        "auc": round(float(np.mean(aucs)), 4),
        "tpr": round(float(np.mean(tprs)), 4),
        "fpr": round(float(np.mean(fprs)), 4),
        "rmse_m": round(float(np.mean(rmses)), 2),
    }


def main() -> None:
    patch_test = load_cartodem_patch(ROOT / "data" / "cartodem" / "arunachal_valley.tif", name="arunachal_valley")
    test_seeds = list(range(100, 110))
    rows = []
    print("=== RAMP COMPARISON: NIS-only (before) vs NIS+CUSUM (after) on held-out Arunachal ===")
    for slope in (0.25, 0.50, 1.00, 2.00, 3.00):
        b = _eval(patch_test, "ramp", slope, test_seeds, "nis_only", nis_t=11.83, cus_t=34.0, win=12)
        a = _eval(patch_test, "ramp", slope, test_seeds, "dual", nis_t=11.83, cus_t=22.0, win=16)
        rows.append({"slope_mps": slope, "before_nis_only": b, "after_nis_cusum": a})
        print(
            f"  {slope:4.2f} m/s | BEFORE AUC={b['auc']:.3f} TPR={b['tpr']:.3f} RMSE={b['rmse_m']:5.1f}m"
            f"  -->  AFTER AUC={a['auc']:.3f} TPR={a['tpr']:.3f} FPR={a['fpr']:.3f} RMSE={a['rmse_m']:5.1f}m"
        )
    out = ROOT / "outputs" / "metrics_v4_cusum_upgrade.json"
    out.write_text(json.dumps({"test_patch": "arunachal_valley", "test_seeds": test_seeds, "ramp_comparison": rows}, indent=2))


if __name__ == "__main__":
    main()
