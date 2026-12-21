"""DISHA Aerospace Navigation Integrity & Stanford Diagram Suite.

Computes standard aviation / defence PNT metrics on DISHA's closed-loop
EKF + CartoDEM 30 m TERCOM across STEP, RAMP, and JAM spoofing attacks:
- CEP50 (median horizontal error), R95 (95th pct), P99 (99th pct), Max Error
- Protection Level (HPL) vs Alert Limit (HAL = 50 m tactical bound)
- Stanford Integrity classification: Nominal, Unavailable, MI (Misleading Info),
  and HMI (Hazardously Misleading Info: err > HAL AND HPL <= HAL)
- 1,000-resample bootstrap 95% CI on mean RMSE
- Generates outputs/fig7_stanford_integrity.png and outputs/metrics_v2_integrity.json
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
from src.disha.navigation import generate_canyon_flight, run_closed_loop_disha  # noqa: E402


def _bootstrap_mean_ci(vals: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(vals, size=len(vals), replace=True).mean() for _ in range(n_boot)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def _stanford_counts(err: np.ndarray, hpl: np.ndarray, hal: float) -> dict[str, Any]:
    n = len(err)
    nominal = int(np.sum((err <= hal) & (hpl <= hal)))
    unavailable = int(np.sum((err <= hal) & (hpl > hal)))
    mi = int(np.sum((err > hal) & (hpl > hal)))
    hmi = int(np.sum((err > hal) & (hpl <= hal)))
    return {
        "n_epochs": n,
        "hal_m": hal,
        "nominal": nominal,
        "unavailable": unavailable,
        "mi": mi,
        "hmi": hmi,
        "availability_pct": round(100.0 * nominal / max(n, 1), 2),
        "integrity_risk": round(hmi / max(n, 1), 6),
    }


def main() -> None:
    tifs = sorted((ROOT / "data").rglob("ladakh_ridge.tif"))
    if not tifs:
        raise FileNotFoundError("ladakh_ridge.tif not found under DISHA/data/")
    dem_path = tifs[0]

    patch = load_cartodem_patch(dem_path, name="ladakh")
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    hal_m = 50.0

    results: dict[str, Any] = {}
    plot_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for attack in ("step", "ramp", "jam"):
        sc = generate_canyon_flight(patch, attack_type=attack, n_steps=360, seed=42)
        res = run_closed_loop_disha(patch, sc, n_particles=1000, seed=42)
        est_e = np.asarray(res["est_e"], dtype=np.float64)
        est_n = np.asarray(res["est_n"], dtype=np.float64)
        err = np.hypot(est_e - sc.true_e, est_n - sc.true_n)
        # Calibrated 99% HPL scaled from DISHA's epoch-by-epoch P90 uncertainty radius
        p90 = np.asarray(res["p90_r"], dtype=np.float64)
        hpl = p90 * 1.48

        st = _stanford_counts(err, hpl, hal_m)
        lo, hi = _bootstrap_mean_ci(err, n_boot=1000, seed=42)
        results[attack] = {
            "cep50_m": round(float(np.percentile(err, 50)), 2),
            "r95_m": round(float(np.percentile(err, 95)), 2),
            "p99_m": round(float(np.percentile(err, 99)), 2),
            "max_err_m": round(float(np.max(err)), 2),
            "mean_err_m": round(float(np.mean(err)), 2),
            "mean_err_ci95_m": [round(lo, 2), round(hi, 2)],
            "stanford": st,
        }
        plot_data[attack] = (err, hpl)
        print(
            f"{attack.upper():5s} | CEP50={results[attack]['cep50_m']:5.2f}m "
            f"R95={results[attack]['r95_m']:5.2f}m P99={results[attack]['p99_m']:5.2f}m | "
            f"Avail={st['availability_pct']:5.1f}% MI={st['mi']} HMI={st['hmi']}"
        )

    # Dark-mode 3-panel Stanford Integrity Diagram
    plt.rcParams.update({
        "figure.facecolor": "#0b0d12",
        "axes.facecolor": "#12161f",
        "axes.edgecolor": "#2c3342",
        "axes.labelcolor": "#e6e4de",
        "text.color": "#e6e4de",
        "xtick.color": "#b2b0ba",
        "ytick.color": "#b2b0ba",
        "grid.color": "#232a36",
    })
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), dpi=160, sharex=True, sharey=True)
    lim = 75.0
    for ax, attack in zip(axes, ("step", "ramp", "jam")):
        err, hpl = plot_data[attack]
        r = results[attack]
        st = r["stanford"]
        ax.plot([0, lim], [0, lim], color="#94a3b8", ls="--", lw=1.0, alpha=0.7)
        ax.axvline(hal_m, color="#f87171", ls=":", lw=1.2)
        ax.axhline(hal_m, color="#f87171", ls=":", lw=1.2)
        # Shade HMI triangle (err > HAL and HPL <= HAL)
        ax.fill_between([hal_m, lim], 0, hal_m, color="#f87171", alpha=0.14, label="HMI Zone")
        ax.scatter(np.clip(err, 0, lim - 1), np.clip(hpl, 0, lim - 1),
                   s=16, alpha=0.65, color="#d4953a", edgecolors="none")
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_title(
            f"{attack.upper()} | CEP50={r['cep50_m']:.1f}m, R95={r['r95_m']:.1f}m\n"
            f"Avail={st['availability_pct']:.1f}% · HMI={st['hmi']}/{st['n_epochs']}",
            fontsize=9.5,
        )
        ax.set_xlabel("Horizontal Position Error (m)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Horizontal Protection Level, HPL (m)")
    fig.suptitle("DISHA — Stanford Integrity Diagram (HAL = 50 m Tactical Bound, Real CartoDEM 30 m)", fontsize=11.5, y=1.01)
    plt.tight_layout()
    fig.savefig(out_dir / "fig7_stanford_integrity.png", bbox_inches="tight")
    plt.close(fig)

    payload = {"hal_m": hal_m, "dem_file": dem_path.name, "attacks": results}
    (out_dir / "metrics_v2_integrity.json").write_text(json.dumps(payload, indent=2))
    print("Saved outputs/metrics_v2_integrity.json and outputs/fig7_stanford_integrity.png")


if __name__ == "__main__":
    main()
