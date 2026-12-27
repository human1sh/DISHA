#!/usr/bin/env python3
"""DISHA v3.1 — 2D Per-Pixel EO Orthorectification & Attitude-Jitter Shift Maps over Real ISRO CartoDEM 30 m.

Propagates LEO orbital ephemeris bias (real IISC00IND P95 = 2.48 m), satellite attitude
pointing jitter (1.5 arcsec @ 505 km LEO), and CartoDEM 30 m terrain slope parallax into
640,000-pixel spatial shift maps for Ladakh Ridge and Arunachal Valley.

Outputs:
  - outputs/metrics_v31_ortho_map.json
  - outputs/fig11_ortho_pixel_shift_map.png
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

from disha.data_io import load_cartodem_patch  # noqa: E402
from disha.geolocation_qa import compute_2d_ortho_shift_map  # noqa: E402
from disha.plots import BG, CYAN, GREEN, GRID, MUTED, TEXT, _style_ax  # noqa: E402


def main() -> None:
    data_dir = ROOT / "data" / "cartodem"
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    ladakh = load_cartodem_patch(data_dir / "ladakh_ridge.tif", "ladakh_ridge", crop_size=800, prefer_steepest=True)
    arunachal = load_cartodem_patch(data_dir / "arunachal_valley.tif", "arunachal_valley", crop_size=800, prefer_steepest=True)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6), facecolor=BG, constrained_layout=True)
    summary = {}

    for row_idx, (patch, title) in enumerate([(ladakh, "Ladakh Ridge (ISRO CartoDEM 30 m)"), (arunachal, "Arunachal Valley (ISRO CartoDEM 30 m)")]):
        res_5m = compute_2d_ortho_shift_map(
            patch, ephemeris_err_m=2.48, attitude_jitter_arcsec=1.5, dem_vert_err_m=4.0, orbit_alt_km=505.0, off_nadir_deg=15.0, gsd_m=5.0
        )
        res_1m = compute_2d_ortho_shift_map(
            patch, ephemeris_err_m=2.48, attitude_jitter_arcsec=1.5, dem_vert_err_m=4.0, orbit_alt_km=505.0, off_nadir_deg=15.0, gsd_m=1.0
        )
        slope = res_5m.pop("_slope_deg")
        px_map = res_5m.pop("_px_shift_map")
        res_1m.pop("_slope_deg")
        res_1m.pop("_px_shift_map")

        summary[patch.name] = {"gsd_5m": res_5m, "gsd_1m": res_1m}
        extent = [patch.e_min / 1000.0, patch.e_max / 1000.0, patch.n_min / 1000.0, patch.n_max / 1000.0]

        ax_s = axes[row_idx, 0]
        _style_ax(ax_s)
        im_s = ax_s.imshow(slope, cmap="cividis", origin="upper", extent=extent, vmin=0, vmax=55)
        cbar_s = fig.colorbar(im_s, ax=ax_s, fraction=0.046, pad=0.03)
        cbar_s.set_label("Terrain Slope (°)", color=TEXT, fontsize=8.5)
        cbar_s.ax.tick_params(colors=MUTED, labelsize=8)
        ax_s.set_xlabel("East (km)")
        ax_s.set_ylabel("North (km)")
        ax_s.set_title(f"{title}\nMean slope {np.mean(slope):.1f}° · P90 {np.percentile(slope, 90):.1f}°", fontsize=10)

        ax_p = axes[row_idx, 1]
        _style_ax(ax_p)
        im_p = ax_p.imshow(px_map, cmap="inferno", origin="upper", extent=extent, vmin=0.8, vmax=2.2)
        cbar_p = fig.colorbar(im_p, ax=ax_p, fraction=0.046, pad=0.03)
        cbar_p.set_label("5 m GSD Pixel Shift (px)", color=TEXT, fontsize=8.5)
        cbar_p.ax.tick_params(colors=MUTED, labelsize=8)
        ax_p.set_xlabel("East (km)")
        ax_p.set_ylabel("North (km)")
        ax_p.set_title(
            f"2D Per-Pixel Shift (5 m GSD, 15° off-nadir, 1.5\" jitter @ 505 km)\n"
            f"P50={res_5m['p50_px']:.2f}px · P95={res_5m['p95_px']:.2f}px · 3-px SLA={res_5m['pass_3px_area_pct']:.1f}%",
            fontsize=10,
        )

    fig.suptitle(
        "DISHA v3.1 — Sovereign ISRO CartoDEM 30 m 2D Per-Pixel EO Orthorectification & Attitude-Jitter Error Maps",
        color=TEXT,
        fontsize=12.5,
        fontweight="bold",
    )
    out_fig = out_dir / "fig11_ortho_pixel_shift_map.png"
    fig.savefig(out_fig, dpi=180, facecolor=BG)
    plt.close(fig)

    out_json = out_dir / "metrics_v31_ortho_map.json"
    out_json.write_text(json.dumps({"schema_version": "3.1", "regions": summary}, indent=2), encoding="utf-8")
    print(f"Saved {out_json} and {out_fig}")
    for k, v in summary.items():
        print(
            f"  [{k:16s}] 5m GSD: P50={v['gsd_5m']['p50_px']:.2f}px P95={v['gsd_5m']['p95_px']:.2f}px "
            f"1px={v['gsd_5m']['pass_1px_area_pct']}% 3px={v['gsd_5m']['pass_3px_area_pct']}% | "
            f"1m GSD P95={v['gsd_1m']['p95_px']:.2f}px"
        )


if __name__ == "__main__":
    main()
