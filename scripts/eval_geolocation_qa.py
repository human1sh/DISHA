#!/usr/bin/env python3
"""DISHA v3.0 — EO Satellite Geolocation Integrity & Pixel-Shift SLA Evaluator.

Evaluates:
  1. Real Indian IGS/NavIC RINEX stations (IISC00IND Bengaluru, IITK00IND Kanpur)
     geolocation residual budgets & 1-px / 3-px L1B->L1C orthorectification SLAs.
  2. Real CartoDEM 30 m terrain slope amplification (ladakh_ridge, arunachal_valley).
  3. Closed-loop EKF + CartoDEM terrain-referenced recovery under calibration step,
     gradual drift ramp, and RF-interference outage — with Stanford Geolocation
     Integrity classification (Nominal, Unavailable, MI, HMI).

Outputs:
  - outputs/metrics_v3_geolocation_qa.json
  - outputs/fig7_geolocation_stanford.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from disha.data_io import load_cartodem_patch, parse_rinex3_obs  # noqa: E402
from disha.geolocation_qa import (  # noqa: E402
    GeolocationSlaResult,
    compute_dem_slope_deg,
    evaluate_gsd_slas,
    evaluate_stanford_integrity,
    plot_geolocation_stanford,
    project_ground_error_m,
    summarize_rinex_geolocation_budget,
)
from disha.navigation import generate_canyon_flight, run_closed_loop_disha  # noqa: E402

HPL_SCALE_FROM_P90 = 1.48  # 99% Rayleigh/Gaussian protection factor from P90 radius
EO_REGIONAL_HAL_M = 50.0
OFF_NADIR_DEG = 15.0
GSD_LIST_M = (1.0, 5.0, 10.0)


def main() -> None:
    data_dir = ROOT / "data"
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Real CartoDEM 30 m terrain slope budgets
    ladakh = load_cartodem_patch(
        data_dir / "cartodem" / "ladakh_ridge.tif", "ladakh_ridge", crop_size=800, prefer_steepest=True
    )
    arunachal = load_cartodem_patch(
        data_dir / "cartodem" / "arunachal_valley.tif", "arunachal_valley", crop_size=800, prefer_steepest=True
    )
    terrain_slopes = {}
    for patch in (ladakh, arunachal):
        slopes = compute_dem_slope_deg(patch)
        terrain_slopes[patch.name] = {
            "mean_slope_deg": round(float(np.mean(slopes)), 2),
            "p90_slope_deg": round(float(np.percentile(slopes, 90)), 2),
            "elev_min_m": round(float(patch.elev.min()), 1),
            "elev_max_m": round(float(patch.elev.max()), 1),
        }

    # 2. Real IISC00IND & IITK00IND RINEX geolocation residual budgets & GSD SLAs
    rinex_qa: Dict[str, Dict] = {}
    gsd_plot_table: Dict[str, List[GeolocationSlaResult]] = {}
    for st, fname in [
        ("IISC00IND", "IISC00IND_R_20251280000_01D_30S_MO.rnx"),
        ("IITK00IND", "IITK00IND_R_20251280000_01D_30S_MO.rnx"),
    ]:
        rp = data_dir / "rinex" / fname
        summary = parse_rinex3_obs(rp, st, max_epochs=2880)
        budget = summarize_rinex_geolocation_budget(summary)
        h_series = budget.pop("horiz_series_m")
        v_series = budget.pop("vert_series_m")
        slas = evaluate_gsd_slas(
            horiz_err_m=h_series,  # type: ignore[arg-type]
            vert_err_m=v_series,  # type: ignore[arg-type]
            gsd_list_m=GSD_LIST_M,
            off_nadir_deg=OFF_NADIR_DEG,
            terrain_slope_deg=0.0,
        )
        budget["gsd_slas_15deg"] = [s.__dict__ for s in slas]
        rinex_qa[st] = budget
        gsd_plot_table[f"{st} (Real RINEX)"] = slas

    # 3. Closed-loop EKF + CartoDEM terrain-referenced recovery under drift/outage
    scenario_map = {
        "step_bias": ("step", "Step Calibration Offset"),
        "gradual_ramp": ("ramp", "Gradual Clock/Ephemeris Drift"),
        "rfi_outage": ("jam", "RF Interference Outage"),
    }
    stanford_metrics: Dict[str, Dict] = {}
    stanford_plot_cases: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}

    # Also compare unmitigated drift vs DISHA QA recovery for 5 m / 10 m EO products
    for key, (atk_code, label) in scenario_map.items():
        sc = generate_canyon_flight(
            ladakh, attack_type=atk_code, n_steps=360, attack_start=80, attack_end=290, seed=42
        )
        cl = run_closed_loop_disha(ladakh, sc, n_particles=1200, sigma_h=8.0, seed=42)
        h_err = np.hypot(cl["est_e"] - sc.true_e, cl["est_n"] - sc.true_n)
        v_err = np.abs(sc.z_baro_obs - sc.true_z)
        g_err = project_ground_error_m(h_err, v_err, off_nadir_deg=OFF_NADIR_DEG, terrain_slope_deg=0.0)
        hpl = HPL_SCALE_FROM_P90 * cl["p90_r"]

        st_res = evaluate_stanford_integrity(g_err, hpl, alert_limit_m=EO_REGIONAL_HAL_M)
        slas = evaluate_gsd_slas(
            horiz_err_m=h_err,
            vert_err_m=v_err,
            gsd_list_m=GSD_LIST_M,
            off_nadir_deg=OFF_NADIR_DEG,
            terrain_slope_deg=0.0,
        )
        stanford_metrics[key] = {
            "label": label,
            "stanford_hal_50m": st_res,
            "gsd_slas_15deg": [s.__dict__ for s in slas],
        }
        stanford_plot_cases[label] = (g_err, hpl, EO_REGIONAL_HAL_M)
        if key == "gradual_ramp":
            gsd_plot_table["DISHA Recovery (Gradual Drift)"] = slas

    # Cartosat-3 reference benchmark: 56 m unmitigated RPC error (VISTAR v2.0 connection)
    cartosat3_ref = {
        "unmitigated_rpc_err_m": 56.0,
        "pixel_shift_at_1m_gsd": 56.0,
        "pixel_shift_at_5m_gsd": 11.2,
        "pixel_shift_at_10m_gsd": 5.6,
        "disha_gradual_drift_p95_m": stanford_metrics["gradual_ramp"]["stanford_hal_50m"]["r95_m"],
        "disha_gradual_drift_hmi": stanford_metrics["gradual_ramp"]["stanford_hal_50m"]["hmi_epochs"],
    }

    plot_geolocation_stanford(
        stanford_cases=stanford_plot_cases,
        gsd_table=gsd_plot_table,
        out_path=out_dir / "fig7_geolocation_stanford.png",
    )

    payload = {
        "schema_version": "3.0",
        "module": "DISHA EO Geolocation Integrity & Orthorectification QA",
        "off_nadir_deg": OFF_NADIR_DEG,
        "gsd_list_m": list(GSD_LIST_M),
        "cartodem_terrain_slopes": terrain_slopes,
        "rinex_station_budgets": rinex_qa,
        "closed_loop_geolocation_integrity": stanford_metrics,
        "eo_rpc_reference_comparison": cartosat3_ref,
    }
    out_json = out_dir / "metrics_v3_geolocation_qa.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_json} and {out_dir / 'fig7_geolocation_stanford.png'}")
    for st, b in rinex_qa.items():
        print(
            f"  [{st}] epochs={b['n_epochs']} mean_cn0={b['mean_cn0_dbhz']} dB-Hz "
            f"horiz_p95={b['horiz_budget_p95_m']} m clean_fpr={b['clean_stream_fpr']}"
        )
    for k, m in stanford_metrics.items():
        s = m["stanford_hal_50m"]
        print(
            f"  [{k:12s}] CEP50={s['cep50_m']:.2f}m R95={s['r95_m']:.2f}m "
            f"Avail={s['availability_pct']:.1f}% MI={s['mi_epochs']} HMI={s['hmi_epochs']}/{s['n_epochs']}"
        )


if __name__ == "__main__":
    main()
