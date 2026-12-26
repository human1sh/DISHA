"""End-to-end DISHA v3.0 pipeline: real Indian data -> space physics -> closed-loop EKF/terrain filter -> ROC/MC -> C++17 benchmark."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "cpp" / "build"))

import disha_tercom  # noqa: E402
from disha.data_io import (  # noqa: E402
    load_cartodem_patch,
    load_gpsjam_india,
    parse_rinex3_nav_keplerian,
    parse_rinex3_obs,
    summarize_gpsjam,
)
from disha.navigation import (  # noqa: E402
    compute_spoof_roc,
    detection_metrics,
    evaluate_tracking,
    generate_canyon_flight,
    likelihood_step_numpy,
    run_closed_loop_disha,
    run_tercom_numpy,
)
from disha.plots import (  # noqa: E402
    plot_cpp_benchmark,
    plot_ekf_tercom_tracking,
    plot_gpsjam_india,
    plot_navic_vs_gps_canyon,
    plot_rinex_observables,
    plot_roc_and_mc,
)
from disha.space_physics import evaluate_canyon_visibility, saastamoinen_ztd  # noqa: E402


def main() -> None:
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = ROOT / "data"

    print("[1/6] Loading real Indian CartoDEM 30 m patches (steepest ridge selection)...")
    ladakh = load_cartodem_patch(data_dir / "cartodem" / "ladakh_ridge.tif", "ladakh_ridge", crop_size=800, prefer_steepest=True)
    arunachal = load_cartodem_patch(data_dir / "cartodem" / "arunachal_valley.tif", "arunachal_valley", crop_size=800, prefer_steepest=True)
    print(f"  Ladakh:    elev {ladakh.elev.min():.0f}-{ladakh.elev.max():.0f} m, std={ladakh.elev.std():.0f} m, dx={ladakh.dx:.1f} m, geoid N={ladakh.geoid_n_m} m")
    print(f"  Arunachal: elev {arunachal.elev.min():.0f}-{arunachal.elev.max():.0f} m, std={arunachal.elev.std():.0f} m, dx={arunachal.dx:.1f} m, geoid N={arunachal.geoid_n_m} m")

    print("[2/6] Parsing real gpsjam.org northern-India interference CSVs...")
    gpsjam_by_date: Dict[str, List[Dict]] = {}
    gpsjam_summary: Dict[str, Dict] = {}
    for dt in ["2025-01-15", "2025-05-08", "2025-05-10", "2025-11-01"]:
        csv_p = data_dir / "gpsjam" / f"{dt}-h3_4.csv"
        if csv_p.exists():
            rows = load_gpsjam_india(csv_p)
            gpsjam_by_date[dt] = rows
            gpsjam_summary[dt] = summarize_gpsjam(rows)
            print(f"  {dt}: {gpsjam_summary[dt]}")
    plot_gpsjam_india(gpsjam_by_date, out_dir / "fig1_gpsjam_india.png")

    print("[3/6] Parsing real Indian IGS MGEX RINEX 3.x obs + broadcast nav (DOY 128, 2025)...")
    ephs = parse_rinex3_nav_keplerian(data_dir / "rinex" / "BRDM00DLR_S_20251280000_01D_MN.rnx.gz", keep_sys=("G", "I"))
    n_gps = sum(1 for e in ephs if e.sys == "G")
    n_navic = sum(1 for e in ephs if e.sys == "I")
    print(f"  Broadcast ephemerides loaded: GPS={n_gps}, NavIC(IRNSS)={n_navic}")

    rinex_summaries = []
    rinex_metrics: Dict[str, Dict] = {}
    for st, fname in [("IISC", "IISC00IND_R_20251280000_01D_30S_MO.rnx"), ("IITK", "IITK00IND_R_20251280000_01D_30S_MO.rnx")]:
        rp = data_dir / "rinex" / fname
        if rp.exists():
            s = parse_rinex3_obs(rp, st, max_epochs=2880)
            rinex_summaries.append(s)
            ztd = saastamoinen_ztd(s.lat_deg, s.height_m, 1013.25 * (1 - 2.25577e-5 * s.height_m) ** 5.25588, 298.15, 0.55)
            rinex_metrics[st] = {
                "lat_deg": round(s.lat_deg, 4),
                "lon_deg": round(s.lon_deg, 4),
                "height_m": round(s.height_m, 1),
                "n_epochs": s.n_epochs,
                "constellations": s.constellations,
                "mean_cn0_dbhz": {c: round(float(np.mean(s.cn0_by_constellation[c])), 2) for c in s.constellations if s.cn0_by_constellation[c]},
                "mean_sats_per_epoch": {c: round(float(np.mean(s.sat_counts_per_epoch[c])), 2) for c in s.constellations},
                "saastamoinen_ztd_m": round(ztd, 4),
            }
            print(f"  {st}: {s.n_epochs} epochs, constellations={s.constellations}, ZTD={ztd:.3f} m")
    if rinex_summaries:
        plot_rinex_observables(rinex_summaries, out_dir / "fig3_rinex_observables.png")

    region_vis = {}
    region_vis_json = {}
    for patch in [ladakh, arunachal]:
        rv = evaluate_canyon_visibility(patch, ephs, n_sites=16, t_samples=24)
        region_vis[patch.name] = rv
        region_vis_json[patch.name] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rv.items() if k not in ("horizon_profile", "az_grid")}
        print(
            f"  Canyon {patch.name}: horizon={rv['mean_horizon_deg']:.1f}°, "
            f"GPS ret={rv['gps_retention_pct']:.1f}%, NavIC ret={rv['navic_retention_pct']:.1f}%, "
            f"PDOP {rv['pdop_gps_median']:.2f}->{rv['pdop_combined_median']:.2f}"
        )
    plot_navic_vs_gps_canyon(region_vis, out_dir / "fig2_navic_vs_gps_canyon.png")

    print("[4/6] Running CLOSED-LOOP DISHA (EKF <-> TERCOM, calibrated sigma_h=8.0 m)...")
    attack_metrics: Dict[str, Dict] = {}
    roc_data: Dict[str, Dict] = {}
    for atk in ["step", "ramp", "jam"]:
        sc = generate_canyon_flight(ladakh, attack_type=atk, n_steps=360, attack_start=80, attack_end=290, seed=42)
        cl = run_closed_loop_disha(ladakh, sc, n_particles=1200, sigma_h=8.0, seed=42)
        tpr, fpr, lat = detection_metrics(sc.is_attacked, cl["alert"])
        # Continuous spoof score: NIS (jam mapped high) + normalized ramp displacement residual
        score = np.nan_to_num(cl["nis"], nan=1e6) + 0.5 * cl["disp_err"]
        roc_fpr, roc_tpr, roc_auc = compute_spoof_roc(sc.is_attacked, score)
        roc_data[atk] = {"fpr": roc_fpr, "tpr": roc_tpr, "auc": roc_auc}

        ins_e = sc.true_e[0] + np.cumsum(sc.d_east_ins)
        ins_n = sc.true_n[0] + np.cumsum(sc.d_north_ins)
        gnss_m = evaluate_tracking(sc, np.nan_to_num(sc.gnss_e, nan=ins_e), np.nan_to_num(sc.gnss_n, nan=ins_n))
        ins_m = evaluate_tracking(sc, ins_e, ins_n)
        disha_m = evaluate_tracking(sc, cl["est_e"], cl["est_n"], p90_r=cl["p90_r"])

        attack_metrics[atk] = {
            "spoof_tpr": round(tpr, 4),
            "spoof_fpr": round(fpr, 4),
            "spoof_roc_auc": round(roc_auc, 4),
            "detection_latency_s": lat,
            "raw_gnss": {k: round(v, 2) for k, v in gnss_m.items()},
            "pure_ins": {k: round(v, 2) for k, v in ins_m.items()},
            "disha_closed_loop": {k: round(v, 2) for k, v in disha_m.items()},
        }
        print(
            f"  [{atk.upper():4s}] TPR={tpr:.3f} FPR={fpr:.3f} AUC={roc_auc:.4f} lat={lat}s | "
            f"INS={ins_m['rmse_attack_m']:.1f}m -> DISHA={disha_m['rmse_attack_m']:.1f}m | "
            f"P90 cov={disha_m['p90_coverage_pct']:.1f}%"
        )
        if atk == "ramp":
            plot_ekf_tercom_tracking(ladakh, sc, cl, cl, out_dir / "fig4_ekf_tercom_tracking.png")

    print("[5/6] Running 20-seed Monte Carlo stability check (Ladakh CartoDEM)...")
    mc_rmse: Dict[str, List[float]] = {"ins": [], "step": [], "ramp": [], "jam": []}
    mc_fpr: Dict[str, List[float]] = {"step": [], "ramp": [], "jam": []}
    for s_idx in range(20):
        sd = 100 + s_idx * 7
        for atk in ["step", "ramp", "jam"]:
            sc_m = generate_canyon_flight(ladakh, attack_type=atk, n_steps=360, attack_start=80, attack_end=290, seed=sd)
            cl_m = run_closed_loop_disha(ladakh, sc_m, n_particles=800, sigma_h=8.0, seed=sd)
            ins_e = sc_m.true_e[0] + np.cumsum(sc_m.d_east_ins)
            ins_n = sc_m.true_n[0] + np.cumsum(sc_m.d_north_ins)
            if atk == "step":
                mc_rmse["ins"].append(evaluate_tracking(sc_m, ins_e, ins_n)["rmse_attack_m"])
            mc_rmse[atk].append(evaluate_tracking(sc_m, cl_m["est_e"], cl_m["est_n"])["rmse_attack_m"])
            _, f_m, _ = detection_metrics(sc_m.is_attacked, cl_m["alert"])
            mc_fpr[atk].append(f_m)
    mc_summary = {
        k: {"mean_m": round(float(np.mean(v)), 2), "std_m": round(float(np.std(v)), 2)}
        for k, v in mc_rmse.items()
    }
    for atk in ["step", "ramp", "jam"]:
        mc_summary[atk]["mean_fpr"] = round(float(np.mean(mc_fpr[atk])), 4)
        print(f"  MC20 {atk.upper():4s}: RMSE={mc_summary[atk]['mean_m']:.1f} ± {mc_summary[atk]['std_m']:.1f} m | mean FPR={mc_summary[atk]['mean_fpr']:.3f}")
    print(f"  MC20 INS : RMSE={mc_summary['ins']['mean_m']:.1f} ± {mc_summary['ins']['std_m']:.1f} m")
    plot_roc_and_mc(roc_data, mc_rmse, out_dir / "fig6_roc_and_mc.png")

    print("[6/6] Verifying C++17 (xorshift64* + Box-Muller + O(N) quantile) parity & scaling...")
    sc_b = generate_canyon_flight(ladakh, attack_type="ramp", n_steps=360, seed=42)
    active_b = np.ones(len(sc_b.true_e), dtype=np.float64)
    rng = np.random.default_rng(123)
    pe_test = rng.uniform(ladakh.e_min + 500, ladakh.e_max - 500, 1000)
    pn_test = rng.uniform(ladakh.n_min + 500, ladakh.n_max - 500, 1000)
    w_py = likelihood_step_numpy(ladakh, pe_test, pn_test, 180.0, 4200.0, 8.0)
    w_cpp = disha_tercom.likelihood_step(ladakh.elev, ladakh.e_min, ladakh.n_max, ladakh.dx, ladakh.dy, pe_test, pn_test, 180.0, 4200.0, 8.0)
    max_parity_err = float(np.max(np.abs(w_py - w_cpp)))
    print(f"  Likelihood parity max |py - cpp| = {max_parity_err:.3e}")

    bench_rows = []
    for n_p in [500, 1000, 2000, 5000]:
        ie = sc_b.true_e[0] + rng.normal(0.0, 12.0, n_p)
        inn = sc_b.true_n[0] + rng.normal(0.0, 12.0, n_p)
        t0 = time.perf_counter()
        run_tercom_numpy(ladakh, ie, inn, sc_b.d_east_ins, sc_b.d_north_ins, sc_b.h_agl_obs, sc_b.z_baro_obs, active_b, 4.2, 8.0, 0.5, 42)
        py_ms = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        disha_tercom.run_tercom(ladakh.elev, ladakh.e_min, ladakh.n_max, ladakh.dx, ladakh.dy, ie, inn, sc_b.d_east_ins, sc_b.d_north_ins, sc_b.h_agl_obs, sc_b.z_baro_obs, active_b, 4.2, 8.0, 0.5, 42)
        cpp_ms = (time.perf_counter() - t0) * 1000.0
        bench_rows.append({"n_particles": n_p, "numpy_ms": round(py_ms, 2), "cpp_ms": round(cpp_ms, 2), "speedup": round(py_ms / max(cpp_ms, 1e-6), 2)})
        print(f"  N={n_p:5d}: NumPy={py_ms:7.2f} ms  C++17={cpp_ms:6.2f} ms  ({py_ms / max(cpp_ms, 1e-6):.1f}x)")
    plot_cpp_benchmark(bench_rows, out_dir / "fig5_cpp_benchmark.png")

    metrics = {
        "project": "DISHA",
        "version": "3.0.0",
        "domain": "Satellite Geolocation Integrity & Environmental Sensor-Drift QA",
        "data_sources": {
            "terrain": "ISRO CartoDEM 30 m (Bhoonidhi: Ladakh N34E077, Arunachal N27E094 — steepest-relief ridge crops)",
            "rf_interference": "gpsjam.org daily H3-res-4 ADS-B NACp grids — Civil Aviation & EO Downlink RFI Monitoring (India bbox)",
            "rinex": "IGS MGEX RINEX 3.x (IISC Bengaluru, IITK Kanpur) + BRDM broadcast nav (GPS + NavIC/IRNSS), 2025-05-08 DOY 128",
        },
        "gpsjam_india": gpsjam_summary,
        "rinex_stations": rinex_metrics,
        "ephemeris_counts": {"GPS": n_gps, "NavIC": n_navic},
        "canyon_visibility": region_vis_json,
        "drift_recovery_ladakh_closed_loop": attack_metrics,
        "monte_carlo_20_seeds": mc_summary,
        "cpp_benchmark": {
            "likelihood_max_parity_err": max_parity_err,
            "scaling": bench_rows,
        },
    }
    (out_dir / "disha_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved {out_dir / 'disha_metrics.json'}")


if __name__ == "__main__":
    main()
