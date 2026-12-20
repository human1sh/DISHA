"""Ground-IMU + EKF NIS spoof guard + NumPy TERCOM particle filter & evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from .data_io import DemPatch, sample_dem_bilinear


@dataclass
class FlightScenario:
    name: str
    attack_type: str  # "none", "step", "ramp", "jam"
    attack_start: int
    attack_end: int
    dt: float
    true_e: np.ndarray
    true_n: np.ndarray
    true_z: np.ndarray
    gnss_e: np.ndarray
    gnss_n: np.ndarray
    gnss_valid: np.ndarray
    d_east_ins: np.ndarray
    d_north_ins: np.ndarray
    h_agl_obs: np.ndarray
    z_baro_obs: np.ndarray
    is_attacked: np.ndarray


def generate_canyon_flight(
    patch: DemPatch,
    attack_type: str = "ramp",
    n_steps: int = 360,
    dt: float = 1.0,
    attack_start: int = 80,
    attack_end: int = 290,
    seed: int = 42,
) -> FlightScenario:
    """Generate a terrain-hugging valley flight over real CartoDEM 30 m with MEMS-IMU drift & GNSS attack."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps, dtype=np.float64) * dt

    # Curved low-altitude corridor across interior of DEM patch (high terrain contrast for TERCOM)
    half_e = (patch.e_max - patch.e_min) * 0.34
    half_n = (patch.n_max - patch.n_min) * 0.28
    u = np.linspace(-1.0, 1.0, n_steps)
    true_e = u * half_e
    true_n = 0.65 * half_n * np.sin(1.4 * np.pi * u) + 0.25 * half_n * np.cos(0.7 * np.pi * u)
    dem_z, _ = sample_dem_bilinear(patch, true_e, true_n)
    true_z = dem_z + 180.0 + 15.0 * np.sin(0.04 * t)  # terrain-following flight ~180 m AGL

    # True displacements
    de_true = np.diff(true_e, prepend=true_e[0])
    dn_true = np.diff(true_n, prepend=true_n[0])

    # Calibrated MEMS-IMU dead-reckoning displacements (bias + random walk per 1 s step)
    bias_e = -0.65  # m/s equivalent uncompensated drift
    bias_n = 0.55
    imu_noise = 1.6
    d_east_ins = de_true + (bias_e * dt) + rng.normal(0.0, imu_noise, n_steps)
    d_north_ins = dn_true + (bias_n * dt) + rng.normal(0.0, imu_noise, n_steps)
    d_east_ins[0] = 0.0
    d_north_ins[0] = 0.0

    # Nominal GNSS observations (5 m 1-sigma horizontal)
    gnss_std = 5.0
    gnss_e = true_e + rng.normal(0.0, gnss_std, n_steps)
    gnss_n = true_n + rng.normal(0.0, gnss_std, n_steps)
    gnss_valid = np.ones(n_steps, dtype=bool)
    is_attacked = np.zeros(n_steps, dtype=bool)

    s, e_idx = int(attack_start), int(min(attack_end, n_steps))
    is_attacked[s:e_idx] = True
    dur = np.arange(e_idx - s, dtype=np.float64)

    if attack_type == "step":
        gnss_e[s:e_idx] += 95.0
        gnss_n[s:e_idx] -= 70.0
    elif attack_type == "ramp":
        # Subtle spoofing ramp: 2.2 m/s east, -1.6 m/s north
        gnss_e[s:e_idx] += 2.2 * dur * dt
        gnss_n[s:e_idx] -= 1.6 * dur * dt
    elif attack_type == "jam":
        gnss_valid[s:e_idx] = False
        gnss_e[s:e_idx] = np.nan
        gnss_n[s:e_idx] = np.nan

    # Radar/laser altimeter AGL + barometric altitude (10 m 1-sigma combined roughness/noise)
    h_agl_obs = (true_z - dem_z) + rng.normal(0.0, 6.0, n_steps)
    z_baro_obs = true_z + rng.normal(0.0, 5.0, n_steps)

    return FlightScenario(
        name=f"{patch.name}_{attack_type}",
        attack_type=attack_type,
        attack_start=s,
        attack_end=e_idx,
        dt=dt,
        true_e=true_e,
        true_n=true_n,
        true_z=true_z,
        gnss_e=gnss_e,
        gnss_n=gnss_n,
        gnss_valid=gnss_valid,
        d_east_ins=d_east_ins,
        d_north_ins=d_north_ins,
        h_agl_obs=h_agl_obs,
        z_baro_obs=z_baro_obs,
        is_attacked=is_attacked,
    )


def run_ekf_spoof_guard(
    sc: FlightScenario,
    nis_thresh: float = 11.83,  # chi2(df=2, p=0.9973)
    gnss_std: float = 5.0,
    proc_std: float = 2.8,
    window: int = 12,
    cusum_thresh_m: float = 34.0,
) -> Dict[str, np.ndarray]:
    """2D EKF with dual spoof guard: instantaneous NIS chi2 test (step/jam) + windowed displacement residual (slow ramp)."""
    n = len(sc.true_e)
    est_e = np.zeros(n)
    est_n = np.zeros(n)
    nis_arr = np.zeros(n)
    alert = np.zeros(n, dtype=bool)

    x = np.array([sc.true_e[0], sc.true_n[0]], dtype=np.float64)
    p = np.eye(2) * (gnss_std**2)
    r = np.eye(2) * (gnss_std**2)
    q = np.eye(2) * (proc_std**2)
    consec_bad = 0

    ins_e = sc.true_e[0] + np.cumsum(sc.d_east_ins)
    ins_n = sc.true_n[0] + np.cumsum(sc.d_north_ins)

    for t in range(n):
        if t > 0:
            x = x + np.array([sc.d_east_ins[t], sc.d_north_ins[t]])
            p = p + q

        if not sc.gnss_valid[t] or not np.isfinite(sc.gnss_e[t]):
            alert[t] = True
            nis_arr[t] = np.nan
            consec_bad += 1
        else:
            z = np.array([sc.gnss_e[t], sc.gnss_n[t]])
            innov = z - x
            # Instantaneous NIS test (catches step spoofs)
            s_mat = (p + r) if consec_bad == 0 else np.eye(2) * (gnss_std**2 + 45.0)
            nis = float(innov @ np.linalg.inv(s_mat) @ innov)
            nis_arr[t] = nis

            # Windowed GNSS-vs-INS displacement check (catches slow ramp spoofing that drags EKF state)
            ramp_trip = False
            if t >= window and np.isfinite(sc.gnss_e[t - window]):
                dg_e = sc.gnss_e[t] - sc.gnss_e[t - window]
                dg_n = sc.gnss_n[t] - sc.gnss_n[t - window]
                di_e = ins_e[t] - ins_e[t - window]
                di_n = ins_n[t] - ins_n[t - window]
                disp_err = float(np.hypot(dg_e - di_e, dg_n - di_n))
                ramp_trip = disp_err > cusum_thresh_m

            if nis > nis_thresh or ramp_trip:
                alert[t] = True
                consec_bad += 1
            else:
                k = p @ np.linalg.inv(p + r)
                x = x + k @ innov
                p = (np.eye(2) - k) @ p
                consec_bad = 0

        est_e[t] = x[0]
        est_n[t] = x[1]

    return {"est_e": est_e, "est_n": est_n, "nis": nis_arr, "alert": alert}


def run_tercom_numpy(
    patch: DemPatch,
    init_e: np.ndarray,
    init_n: np.ndarray,
    d_east: np.ndarray,
    d_north: np.ndarray,
    h_agl: np.ndarray,
    z_baro: np.ndarray,
    active_mask: np.ndarray,
    proc_std: float = 4.5,
    sigma_h: float = 12.0,
    resample_ess_frac: float = 0.5,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Reference NumPy systematic-resampling TERCOM particle filter."""
    rng = np.random.default_rng(seed)
    n_p = len(init_e)
    n_t = len(d_east)
    pe = init_e.astype(np.float64).copy()
    pn = init_n.astype(np.float64).copy()
    w = np.full(n_p, 1.0 / n_p, dtype=np.float64)

    est_e = np.zeros(n_t)
    est_n = np.zeros(n_t)
    std_e = np.zeros(n_t)
    std_n = np.zeros(n_t)
    p50_r = np.zeros(n_t)
    p90_r = np.zeros(n_t)
    ess_arr = np.zeros(n_t)
    inv_2sig2 = -0.5 / (sigma_h * sigma_h)

    for t in range(n_t):
        pe += d_east[t] + rng.normal(0.0, proc_std, n_p)
        pn += d_north[t] + rng.normal(0.0, proc_std, n_p)

        do_upd = bool(active_mask[t] > 0.5) and np.isfinite(h_agl[t]) and np.isfinite(z_baro[t])
        if do_upd:
            z_dem, in_b = sample_dem_bilinear(patch, pe, pn)
            err = h_agl[t] - (z_baro[t] - z_dem)
            ll = np.where(in_b & np.isfinite(z_dem), err * err * inv_2sig2, -25.0)
            lw = np.log(np.maximum(w, 1e-300)) + ll
            lw -= np.max(lw)
            w = np.exp(lw)
            ws = np.sum(w)
            w = w / ws if ws > 0.0 else np.full(n_p, 1.0 / n_p)

        me = float(np.sum(w * pe))
        mn = float(np.sum(w * pn))
        ve = float(np.sum(w * (pe - me) ** 2))
        vn = float(np.sum(w * (pn - mn) ** 2))
        radii = np.hypot(pe - me, pn - mn)
        order = np.argsort(radii)
        cw = np.cumsum(w[order])
        r50 = float(radii[order[min(int(np.searchsorted(cw, 0.50)), n_p - 1)]])
        r90 = float(radii[order[min(int(np.searchsorted(cw, 0.90)), n_p - 1)]])
        ess = float(1.0 / np.sum(w * w))

        est_e[t], est_n[t] = me, mn
        std_e[t], std_n[t] = np.sqrt(max(ve, 0.0)), np.sqrt(max(vn, 0.0))
        p50_r[t], p90_r[t] = r50, r90
        ess_arr[t] = ess

        if do_upd and ess < resample_ess_frac * n_p:
            u0 = rng.random() / n_p
            positions = u0 + np.arange(n_p) / n_p
            cdf = np.cumsum(w)
            idx = np.clip(np.searchsorted(cdf, positions), 0, n_p - 1)
            pe, pn = pe[idx], pn[idx]
            w.fill(1.0 / n_p)

    return {
        "est_e": est_e,
        "est_n": est_n,
        "std_e": std_e,
        "std_n": std_n,
        "p50_r": p50_r,
        "p90_r": p90_r,
        "ess": ess_arr,
    }


def likelihood_step_numpy(
    patch: DemPatch, pe: np.ndarray, pn: np.ndarray, h_agl_obs: float, z_baro: float, sigma_h: float
) -> np.ndarray:
    z_dem, in_b = sample_dem_bilinear(patch, pe, pn)
    err = h_agl_obs - (z_baro - z_dem)
    lw = np.where(in_b & np.isfinite(z_dem), -0.5 * (err / sigma_h) ** 2, -25.0)
    lw -= np.max(lw)
    w = np.exp(lw)
    return w / np.sum(w)


def evaluate_tracking(
    sc: FlightScenario,
    est_e: np.ndarray,
    est_n: np.ndarray,
    p90_r: np.ndarray | None = None,
) -> Dict[str, float]:
    err = np.hypot(est_e - sc.true_e, est_n - sc.true_n)
    atk = sc.is_attacked
    out = {
        "rmse_all_m": float(np.sqrt(np.mean(err**2))),
        "rmse_attack_m": float(np.sqrt(np.mean(err[atk] ** 2))) if np.any(atk) else 0.0,
        "p50_err_m": float(np.percentile(err, 50)),
        "p90_err_m": float(np.percentile(err, 90)),
        "max_err_m": float(np.max(err)),
    }
    if p90_r is not None:
        out["p90_coverage_pct"] = float(100.0 * np.mean(err <= p90_r))
        out["mean_p90_radius_m"] = float(np.mean(p90_r[atk])) if np.any(atk) else float(np.mean(p90_r))
    return out


def run_closed_loop_disha(
    patch: DemPatch,
    sc: FlightScenario,
    nis_thresh: float = 11.83,
    gnss_std: float = 5.0,
    proc_std: float = 2.8,
    window: int = 12,
    cusum_thresh_m: float = 34.0,
    n_particles: int = 1000,
    tercom_proc_std: float = 4.2,
    sigma_h: float = 8.0,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Closed-loop DISHA: EKF dual spoof guard + online TERCOM particle filter feedback.

    During spoof/jam hold, TERCOM anchors the EKF state so returning clean GNSS
    passes the NIS gate immediately and post-attack FPR collapses near zero.
    """
    rng = np.random.default_rng(seed)
    n = len(sc.true_e)
    est_e = np.zeros(n)
    est_n = np.zeros(n)
    p50_r = np.zeros(n)
    p90_r = np.zeros(n)
    nis_arr = np.zeros(n)
    disp_arr = np.zeros(n)
    alert = np.zeros(n, dtype=bool)

    x = np.array([sc.true_e[0], sc.true_n[0]], dtype=np.float64)
    p = np.eye(2) * (gnss_std**2)
    r = np.eye(2) * (gnss_std**2)
    q = np.eye(2) * (proc_std**2)

    pe = x[0] + rng.normal(0.0, 10.0, n_particles)
    pn = x[1] + rng.normal(0.0, 10.0, n_particles)
    w = np.full(n_particles, 1.0 / n_particles, dtype=np.float64)
    inv_2sig2 = -0.5 / (sigma_h * sigma_h)

    ins_e = sc.true_e[0] + np.cumsum(sc.d_east_ins)
    ins_n = sc.true_n[0] + np.cumsum(sc.d_north_ins)
    consec_bad = 0

    for t in range(n):
        de, dn = float(sc.d_east_ins[t]), float(sc.d_north_ins[t])
        if t > 0:
            x = x + np.array([de, dn])
            p = p + q
            pe += de + rng.normal(0.0, tercom_proc_std, n_particles)
            pn += dn + rng.normal(0.0, tercom_proc_std, n_particles)

        # Always run lightweight DEM likelihood check so particle cloud tracks terrain tightly
        if np.isfinite(sc.h_agl_obs[t]) and np.isfinite(sc.z_baro_obs[t]):
            z_dem, in_b = sample_dem_bilinear(patch, pe, pn)
            err = z_dem - (sc.z_baro_obs[t] - sc.h_agl_obs[t])
            ll = np.where(in_b & np.isfinite(z_dem), err * err * inv_2sig2, -25.0)
            lw = np.log(np.maximum(w, 1e-300)) + ll
            lw -= np.max(lw)
            w = np.exp(lw)
            ws = np.sum(w)
            w = w / ws if ws > 0.0 else np.full(n_particles, 1.0 / n_particles)

        me = float(np.sum(w * pe))
        mn = float(np.sum(w * pn))
        ve = float(np.sum(w * (pe - me) ** 2))
        vn = float(np.sum(w * (pn - mn) ** 2))
        radii = np.hypot(pe - me, pn - mn)
        order = np.argsort(radii)
        cw = np.cumsum(w[order])
        r50 = float(radii[order[min(int(np.searchsorted(cw, 0.50)), n_particles - 1)]])
        r90 = float(radii[order[min(int(np.searchsorted(cw, 0.90)), n_particles - 1)]])
        ess = float(1.0 / np.sum(w * w))

        # Dual spoof guard evaluated against the TERCOM-anchored state x
        disp_err = 0.0
        ramp_trip = False
        if t >= window and np.isfinite(sc.gnss_e[t]) and np.isfinite(sc.gnss_e[t - window]):
            dg_e = sc.gnss_e[t] - sc.gnss_e[t - window]
            dg_n = sc.gnss_n[t] - sc.gnss_n[t - window]
            di_e = ins_e[t] - ins_e[t - window]
            di_n = ins_n[t] - ins_n[t - window]
            disp_err = float(np.hypot(dg_e - di_e, dg_n - di_n))
            ramp_trip = disp_err > cusum_thresh_m
        disp_arr[t] = disp_err

        if not sc.gnss_valid[t] or not np.isfinite(sc.gnss_e[t]):
            alert[t] = True
            nis_arr[t] = np.nan
            consec_bad += 1
        else:
            z = np.array([sc.gnss_e[t], sc.gnss_n[t]])
            innov = z - x
            # During spoof-hold compare against anchored TERCOM covariance so returning clean GNSS passes
            s_mat = (p + r) if consec_bad == 0 else np.diag([max(ve, 25.0) + r[0, 0], max(vn, 25.0) + r[1, 1]])
            nis = float(innov @ np.linalg.inv(s_mat) @ innov)
            nis_arr[t] = nis
            if nis > nis_thresh or ramp_trip:
                alert[t] = True
                consec_bad += 1
            else:
                # Clean GNSS accepted: update EKF and gently re-center particle cloud if recovering
                k = p @ np.linalg.inv(p + r)
                x = x + k @ innov
                p = (np.eye(2) - k) @ p
                if consec_bad > 0:
                    pe = x[0] + rng.normal(0.0, gnss_std * 1.5, n_particles)
                    pn = x[1] + rng.normal(0.0, gnss_std * 1.5, n_particles)
                    w.fill(1.0 / n_particles)
                consec_bad = 0

        if alert[t]:
            # Closed-loop feedback: anchor EKF state to TERCOM terrain estimate
            x = np.array([me, mn], dtype=np.float64)
            p = np.diag([max(ve, 16.0), max(vn, 16.0)])
            est_e[t], est_n[t] = me, mn
            p50_r[t], p90_r[t] = r50, r90
        else:
            est_e[t], est_n[t] = x[0], x[1]
            p50_r[t] = float(1.177 * np.sqrt(0.5 * (p[0, 0] + p[1, 1])))
            p90_r[t] = float(2.146 * np.sqrt(0.5 * (p[0, 0] + p[1, 1])))

        if ess < 0.5 * n_particles:
            u0 = rng.random() / n_particles
            positions = u0 + np.arange(n_particles) / n_particles
            cdf = np.cumsum(w)
            idx = np.clip(np.searchsorted(cdf, positions), 0, n_particles - 1)
            pe, pn = pe[idx], pn[idx]
            w.fill(1.0 / n_particles)

    return {
        "est_e": est_e,
        "est_n": est_n,
        "p50_r": p50_r,
        "p90_r": p90_r,
        "nis": nis_arr,
        "disp_err": disp_arr,
        "alert": alert,
    }


def compute_spoof_roc(y_true: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute ROC curve (FPR, TPR, AUC) from continuous anomaly scores."""
    valid = np.isfinite(scores)
    yt = y_true[valid].astype(np.int32)
    sc = scores[valid].astype(np.float64)
    if yt.sum() == 0 or (len(yt) - yt.sum()) == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), 0.5
    order = np.argsort(-sc)
    yt = yt[order]
    tps = np.cumsum(yt)
    fps = np.cumsum(1 - yt)
    tpr = np.concatenate([[0.0], tps / max(yt.sum(), 1), [1.0]])
    fpr = np.concatenate([[0.0], fps / max(len(yt) - yt.sum(), 1), [1.0]])
    auc = float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))
    return fpr, tpr, auc


def detection_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, int]:
    """Return (TPR, FPR, detection_latency_steps)."""
    tp = int(np.sum(y_true & y_pred))
    fn = int(np.sum(y_true & ~y_pred))
    fp = int(np.sum(~y_true & y_pred))
    tn = int(np.sum(~y_true & ~y_pred))
    tpr = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    atk_idx = np.where(y_true)[0]
    if len(atk_idx) == 0:
        return tpr, fpr, -1
    first_atk = int(atk_idx[0])
    det = np.where(y_pred[first_atk:])[0]
    lat = int(det[0]) if len(det) > 0 else -1
    return float(tpr), float(fpr), lat
