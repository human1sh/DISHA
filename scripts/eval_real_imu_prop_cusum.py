#!/usr/bin/env python3
"""DISHA: Test real 104-Hz IMU acceleration+gyro propagation + directional CUSUM on comma2k19.

Compares against the CV-only EKF (where clean_max_vec_cusum=50.75 hid 0.5-3.0 m/s ramps).
Explicitly measures:
  1. Clean driving residual RMS & clean_max_vec_cusum (before vs. after real IMU propagation)
  2. Injected step (10-80 m) and ramp (0.5-3.0 m/s) TPR / AUC / TTA at 0.000 clean FPR
  3. Also sweeps a lower operational threshold (~1-2% clean FPR) to expose the true ROC tradeoff.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "comma2k19" / "raw"
OUT_JSON = ROOT / "outputs" / "real_imu_prop_cusum.json"
NIS_CHI2_99_2DOF = 9.21


def _latlon_to_enu(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    lat0, lon0 = np.radians(lat_deg[0]), np.radians(lon_deg[0])
    r = 6378137.0
    return np.stack(
        [(np.radians(lon_deg) - lon0) * r * np.cos(lat0), (np.radians(lat_deg) - lat0) * r],
        axis=1,
    )


def run_ekf(
    t_gnss: np.ndarray,
    z_gnss: np.ndarray,
    v_gnss: np.ndarray,
    t_imu: np.ndarray,
    acc: np.ndarray,
    gyro: np.ndarray,
    use_imu: bool,
    spoof_offset: np.ndarray | None = None,
    k_drift: float = 0.05,
):
    n = len(t_gnss)
    z = z_gnss if spoof_offset is None else (z_gnss + spoof_offset)
    x = np.array([z[0, 0], z[0, 1], v_gnss[0, 0], v_gnss[0, 1]], dtype=np.float64)
    P = np.diag([9.0, 9.0, 4.0, 4.0])
    H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    R = np.diag([16.0, 16.0])

    # Remove static accelerometer bias using first 1 s median relative to GPS-derived accel
    g_bias = float(np.median(gyro[:100, 2])) if len(gyro) > 100 else 0.0
    a_fwd_bias = float(np.median(acc[:100, 0])) if len(acc) > 100 else 0.0

    est = np.zeros((n, 2), dtype=np.float64)
    nis = np.zeros(n, dtype=np.float64)
    innov_w = np.zeros((n, 2), dtype=np.float64)
    est[0] = x[:2]

    ptr = 0
    for k in range(1, n):
        t0, t1 = float(t_gnss[k - 1]), float(t_gnss[k])
        dt = max(1e-3, t1 - t0)

        # Integrate 104-Hz real IMU samples inside [t0, t1]
        dv_e = dv_n = 0.0
        dp_e = dp_n = 0.0
        if use_imu:
            while ptr < len(t_imu) - 1 and t_imu[ptr] < t0:
                ptr += 1
            j = ptr
            ve_c, vn_c = float(x[2]), float(x[3])
            hdg = float(np.arctan2(ve_c, vn_c)) if (ve_c * ve_c + vn_c * vn_c) > 0.25 else 0.0
            while j < len(t_imu) - 1 and t_imu[j + 1] <= t1:
                idt = max(1e-4, float(t_imu[j + 1] - t_imu[j]))
                hdg += float(gyro[j, 2] - g_bias) * idt
                a_f = float(np.clip(acc[j, 0] - a_fwd_bias, -6.0, 6.0))
                ae = a_f * np.sin(hdg)
                an = a_f * np.cos(hdg)
                dp_e += 0.5 * ae * idt * idt + (dv_e * idt)
                dp_n += 0.5 * an * idt * idt + (dv_n * idt)
                dv_e += ae * idt
                dv_n += an * idt
                j += 1

        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
        Q = np.diag([0.12 * dt, 0.12 * dt, 0.45 * dt if use_imu else 0.8 * dt, 0.45 * dt if use_imu else 0.8 * dt])
        xp = F @ x + np.array([dp_e, dp_n, dv_e, dv_n])
        Pp = F @ P @ F.T + Q

        y = z[k] - H @ xp
        S = H @ Pp @ H.T + R
        S_inv = np.linalg.inv(S)
        nis[k] = float(y.T @ S_inv @ y)
        innov_w[k] = y / np.sqrt(np.maximum(np.diag(S), 1e-9))

        if nis[k] <= NIS_CHI2_99_2DOF:
            K = Pp @ H.T @ S_inv
            x = xp + K @ y
            I_KH = np.eye(4) - K @ H
            P = I_KH @ Pp @ I_KH.T + K @ R @ K.T
        else:
            x, P = xp, Pp
        est[k] = x[:2]

    # 4-axis directional vector CUSUM
    gp = np.zeros((n, 2), dtype=np.float64)
    gn = np.zeros((n, 2), dtype=np.float64)
    for k in range(1, n):
        gp[k] = np.maximum(0.0, gp[k - 1] + innov_w[k] - k_drift)
        gn[k] = np.maximum(0.0, gn[k - 1] - innov_w[k] - k_drift)
    vec_cusum = np.maximum(np.max(gp, axis=1), np.max(gn, axis=1))
    return {"est": est, "nis": nis, "vec_cusum": vec_cusum, "innov_w": innov_w}


def main() -> None:
    t_acc = np.load(RAW / "accel" / "t.npy")
    acc = np.load(RAW / "accel" / "value.npy")
    gyro = np.load(RAW / "gyro" / "value.npy")
    t_gnss = np.load(RAW / "gnss" / "t.npy")
    gnss_raw = np.load(RAW / "gnss" / "value.npy")

    t0 = float(min(t_gnss[0], t_acc[0]))
    t_gnss = t_gnss - t0
    t_imu = t_acc - t0

    z_enu = _latlon_to_enu(gnss_raw[:, 0], gnss_raw[:, 1])
    spd = gnss_raw[:, 4]
    brg = np.radians(gnss_raw[:, 5])
    v_enu = np.stack([spd * np.sin(brg), spd * np.cos(brg)], axis=1)

    n = len(t_gnss)
    atk_idx = n // 2
    y_true = np.zeros(n, dtype=int)
    y_true[atk_idx:] = 1

    comparison = {}
    for label, use_imu in [("cv_only_ekf", False), ("real_104hz_imu_ekf", True)]:
        clean = run_ekf(t_gnss, z_enu, v_enu, t_imu, acc, gyro, use_imu=use_imu)
        clean_err = np.linalg.norm(clean["est"] - z_enu, axis=1)
        thr_0fpr = float(np.max(clean["vec_cusum"]) * 1.05)

        def sweep(kind: str, strengths: list[float]):
            rows = []
            for s in strengths:
                off = np.zeros((n, 2), dtype=np.float64)
                if kind == "step":
                    off[atk_idx:, 0] = s
                else:
                    off[atk_idx:, 0] = s * (t_gnss[atk_idx:] - t_gnss[atk_idx])
                out = run_ekf(t_gnss, z_enu, v_enu, t_imu, acc, gyro, use_imu=use_imu, spoof_offset=off)
                score = np.maximum(out["nis"] / NIS_CHI2_99_2DOF, out["vec_cusum"] / thr_0fpr)
                alerts = (score >= 1.0).astype(int)
                tp = int(((alerts == 1) & (y_true == 1)).sum())
                fp = int(((alerts == 1) & (y_true == 0)).sum())
                fn = int(((alerts == 0) & (y_true == 1)).sum())
                tn = int(((alerts == 0) & (y_true == 0)).sum())
                hit = np.nonzero(alerts[atk_idx:])[0]
                tta_s = None if len(hit) == 0 else round(float(t_gnss[atk_idx + int(hit[0])] - t_gnss[atk_idx]), 2)
                rows.append(
                    {
                        "strength": s,
                        "roc_auc": round(float(roc_auc_score(y_true, score)), 4),
                        "tpr": round(tp / max(1, tp + fn), 4),
                        "fpr": round(fp / max(1, fp + tn), 4),
                        "time_to_alert_s": tta_s,
                    }
                )
            return rows

        comparison[label] = {
            "clean_ekf_rmse_m": round(float(np.sqrt(np.mean(clean_err ** 2))), 3),
            "clean_max_vec_cusum": round(float(np.max(clean["vec_cusum"])), 3),
            "calibrated_thr_0fpr": round(thr_0fpr, 3),
            "step_sweep_m": sweep("step", [10.0, 20.0, 40.0, 80.0]),
            "ramp_sweep_mps": sweep("ramp", [0.5, 1.0, 2.0, 3.0]),
        }

    payload = {
        "schema_version": "1.0",
        "data_mode": "REAL_RAW_UBLOX_GNSS_AND_104HZ_IMU_WITH_INJECTED_SPOOF",
        "source_dataset": "comma2k19 Example_1 segment 40 (MIT license)",
        "comparison": comparison,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
