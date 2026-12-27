#!/usr/bin/env python3
"""DISHA v3.1 — Real Observation-Domain RINEX Dual-Frequency Ionospheric TEC & Tropospheric ZTD.

Extracts real GPS L1/L2 (C1C/C2W) geometry-free ionospheric delay & diurnal Vertical TEC
directly from Indian IGS/NavIC reference stations (IISC00IND Bengaluru & IITK00IND Kanpur,
DOY 128, 2025) alongside Saastamoinen zenith tropospheric delay (ZTD).

Outputs:
  - outputs/metrics_v31_rinex_atmosphere.json
  - outputs/fig12_rinex_ionosphere_tec.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from disha.plots import AMBER, BG, CYAN, GREEN, GRID, TEXT, _style_ax  # noqa: E402
from disha.space_physics import extract_rinex3_ionosphere_tec  # noqa: E402


def main() -> None:
    rinex_dir = ROOT / "data" / "rinex"
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    stations = [
        ("IISC00IND", "IISC00IND_R_20251280000_01D_30S_MO.rnx", "IISc Bengaluru (13.0°N)", CYAN),
        ("IITK00IND", "IITK00IND_R_20251280000_01D_30S_MO.rnx", "IIT Kanpur (26.5°N)", AMBER),
    ]

    results = {}
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), facecolor=BG, constrained_layout=True)

    for st, fname, label, col in stations:
        res = extract_rinex3_ionosphere_tec(rinex_dir / fname, station=st, step_epochs=10)
        hrs = res.pop("_hours_utc")
        vtec = res.pop("_vtec_tecu")
        delay_m = res.pop("_l1_delay_m")
        results[st] = res

        # Convert UTC to IST (UTC + 5.5 h) for Indian solar-time interpretation
        ist = (hrs + 5.5) % 24.0
        order = np.argsort(ist)
        axes[0].plot(ist[order], vtec[order], color=col, lw=2.0, label=f"{label} (peak {res['vtec_peak_tecu']:.1f} TECU)")
        axes[1].plot(ist[order], delay_m[order], color=col, lw=2.0, label=f"{label} Iono L1 (peak {res['l1_iono_delay_peak_m']:.2f} m)")
        axes[1].axhline(res["saastamoinen_ztd_m"], color=col, ls="--", lw=1.3, alpha=0.8, label=f"{st} Tropo ZTD ({res['saastamoinen_ztd_m']:.2f} m)")

    _style_ax(axes[0])
    axes[0].set_xlabel("Indian Standard Time — IST (hours)")
    axes[0].set_ylabel("Vertical Total Electron Content — VTEC (TECU)")
    axes[0].set_title("Real Observation-Domain Dual-Freq (C1C/C2W) Diurnal VTEC", fontsize=10.5)
    axes[0].set_xlim(0, 24)
    axes[0].legend(loc="upper left", fontsize=8.3, facecolor=BG, edgecolor=GRID, labelcolor=TEXT)

    _style_ax(axes[1])
    axes[1].set_xlabel("Indian Standard Time — IST (hours)")
    axes[1].set_ylabel("Zenith Atmospheric Path Delay (m)")
    axes[1].set_title("L1 Ionospheric Range Delay vs Saastamoinen Tropospheric ZTD", fontsize=10.5)
    axes[1].set_xlim(0, 24)
    axes[1].legend(loc="upper left", fontsize=8.0, facecolor=BG, edgecolor=GRID, labelcolor=TEXT)

    fig.suptitle(
        "DISHA v3.1 — Real Indian Atmospheric Path-Delay Physics (IISC00IND & IITK00IND · DOY 128, 2025)",
        color=TEXT,
        fontsize=12.2,
        fontweight="bold",
    )
    out_fig = out_dir / "fig12_rinex_ionosphere_tec.png"
    fig.savefig(out_fig, dpi=180, facecolor=BG)
    plt.close(fig)

    payload = {
        "schema_version": "3.1",
        "module": "Observation-Domain RINEX Dual-Frequency Ionospheric TEC & Tropospheric ZTD",
        "doy": "2025-128 (2025-05-08)",
        "stations": results,
    }
    out_json = out_dir / "metrics_v31_rinex_atmosphere.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_json} and {out_fig}")
    for st, r in results.items():
        print(
            f"  [{st}] epochs={r['n_sampled_epochs']} dual_sats={r['mean_dual_freq_sats']} "
            f"VTEC={r['vtec_min_tecu']}-{r['vtec_peak_tecu']} TECU (peak {r['vtec_peak_utc_hr']} UTC) "
            f"L1_delay_peak={r['l1_iono_delay_peak_m']} m | ZTD={r['saastamoinen_ztd_m']} m"
        )


if __name__ == "__main__":
    main()
