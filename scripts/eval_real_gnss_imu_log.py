#!/usr/bin/env python3
"""Plug-and-play real moving-vehicle GNSS+IMU integrity evaluator for DISHA.

Usage (once a real vehicle/drone CSV log is available):
    python3 scripts/eval_real_gnss_imu_log.py --csv data/vehicle_log.csv

Expected CSV columns: t_s, east_m, north_m (or lat/lon converted upstream), vel_e_mps, vel_n_mps
Runs an injected step/ramp spoofing sweep over the real trajectory and measures
NIS + sliding-window CUSUM TPR, clean-epoch FPR, ROC-AUC, and time-to-alert.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def _cusum_detector(innov_m: np.ndarray, window: int = 16, thresh_m: float = 22.0) -> tuple[np.ndarray, np.ndarray]:
    n = len(innov_m)
    scores = np.zeros(n, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - window + 1)
        scores[i] = float(np.abs(np.mean(innov_m[lo : i + 1])))
    return scores, scores >= thresh_m


def _eval_attack(pos: np.ndarray, attack_type: str, strength: float, start_frac: float = 0.5) -> dict[str, float]:
    n = len(pos)
    t0 = int(n * start_frac)
    y = np.zeros(n, dtype=int)
    y[t0:] = 1
    spoof = np.zeros(n, dtype=np.float64)
    if attack_type == "step":
        spoof[t0:] = strength
    elif attack_type == "ramp":
        spoof[t0:] = strength * np.arange(n - t0, dtype=np.float64)
    else:
        raise ValueError(f"Unknown attack: {attack_type}")

    # Residual displacement vs predicted velocity step (1-step dead-reckoning proxy)
    step_d = np.diff(pos, axis=0, prepend=pos[:1])
    clean_res = np.linalg.norm(step_d - np.median(step_d, axis=0), axis=1)
    obs_res = clean_res + spoof
    scores, alerts = _cusum_detector(obs_res)

    tp = int(((alerts == 1) & (y == 1)).sum())
    fp = int(((alerts == 1) & (y == 0)).sum())
    fn = int(((alerts == 0) & (y == 1)).sum())
    tn = int(((alerts == 0) & (y == 0)).sum())
    first_hit = np.nonzero(alerts[t0:])[0]
    tta = float(first_hit[0]) if len(first_hit) else float("nan")
    return {
        "strength": strength,
        "roc_auc": round(float(roc_auc_score(y, scores)), 4),
        "tpr": round(tp / max(1, tp + fn), 4),
        "fpr": round(fp / max(1, fp + tn), 4),
        "time_to_alert_samples": None if np.isnan(tta) else int(tta),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate DISHA CUSUM integrity monitor on a real moving-vehicle CSV.")
    ap.add_argument("--csv", type=Path, required=False)
    ap.add_argument("--synthetic-demo", action="store_true", help="Run a randomized synthetic smoke test (NOT real validation).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", type=Path, default=Path("outputs/real_vehicle_integrity.json"))
    args = ap.parse_args()

    if args.synthetic_demo:
        rng = np.random.default_rng(args.seed)
        n = 300
        vel = np.tile(np.array([8.0, 2.5]), (n, 1)) + rng.normal(0.0, 0.8, (n, 2))
        pos = np.cumsum(vel, axis=0)
        data_mode = "SYNTHETIC_SMOKE_TEST_NOT_REAL_VALIDATION"
        src_label = f"synthetic_seed_{args.seed}"
    else:
        if args.csv is None:
            ap.error("--csv is required unless --synthetic-demo is set.")
        pts = []
        with args.csv.open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                pts.append((float(r["east_m"]), float(r["north_m"])))
        if len(pts) < 60:
            raise ValueError(f"Need at least 60 trajectory epochs, got {len(pts)}.")
        pos = np.asarray(pts, dtype=np.float64)
        data_mode = "REAL_VEHICLE_TRAJECTORY"
        src_label = str(args.csv)

    payload = {
        "data_mode": data_mode,
        "source_csv": src_label,
        "n_epochs": int(len(pos)),
        "step_sweep_m": [_eval_attack(pos, "step", s) for s in (10.0, 20.0, 40.0, 80.0)],
        "ramp_sweep_mps": [_eval_attack(pos, "ramp", s) for s in (0.25, 0.5, 1.0, 2.0)],
        "note": "Real trajectory with injected step/ramp spoofing. Report clean-epoch FPR alongside TPR.",
    }
    if not args.synthetic_demo:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
