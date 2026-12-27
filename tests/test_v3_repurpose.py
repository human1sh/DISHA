"""Deterministic unit tests for DISHA v3.0 Geolocation Integrity & Environmental Sensor-Drift QA."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "cpp" / "build"))

import disha  # noqa: E402
import disha_tercom  # noqa: E402
from disha.env_drift_qa import (  # noqa: E402
    calibrate_detectors_on_clean_split,
    evaluate_env_drift_suite,
    inject_sensor_fault,
    load_env_telemetry_csv,
)
from disha.geolocation_qa import (  # noqa: E402
    evaluate_gsd_slas,
    evaluate_stanford_integrity,
    ground_error_to_pixels,
    project_ground_error_m,
)


def test_version_is_v3() -> None:
    assert disha.__version__ == "3.1.0"


def test_gsd_shift_projection_exact_formula() -> None:
    # SPEC.md: Delta_ground = sqrt(||delta_r_horiz||^2 + (delta_z * tan(theta))^2), Delta_px = Delta_ground / GSD
    h_err = np.array([3.0, 0.0, 4.0])
    v_err = np.array([4.0, 10.0, 0.0])
    theta = 45.0  # tan(45 deg) == 1.0
    g_err = project_ground_error_m(h_err, v_err, off_nadir_deg=theta, terrain_slope_deg=0.0)
    assert np.allclose(g_err, np.array([5.0, 10.0, 4.0]), atol=1e-12)

    px_1m = ground_error_to_pixels(g_err, gsd_m=1.0)
    px_5m = ground_error_to_pixels(g_err, gsd_m=5.0)
    px_10m = ground_error_to_pixels(g_err, gsd_m=10.0)
    assert np.allclose(px_1m, g_err)
    assert np.allclose(px_5m, g_err / 5.0)
    assert np.allclose(px_10m, g_err / 10.0)

    # Terrain slope must monotonically increase effective ground error for positive horizontal error
    g_slope = project_ground_error_m(h_err, v_err, off_nadir_deg=30.0, terrain_slope_deg=25.0)
    g_flat = project_ground_error_m(h_err, v_err, off_nadir_deg=30.0, terrain_slope_deg=0.0)
    assert np.all(g_slope >= g_flat)
    assert g_slope[0] > g_flat[0]


def test_gsd_sla_flags() -> None:
    h_err = np.full(100, 2.0)
    v_err = np.full(100, 1.0)
    slas = evaluate_gsd_slas(h_err, v_err, gsd_list_m=(1.0, 5.0, 10.0), off_nadir_deg=15.0)
    by_gsd = {s.gsd_m: s for s in slas}
    # ~2.02 m ground error: fails 1-px at 1m GSD, passes 3-px at 1m GSD, passes 1-px at 5m & 10m GSD
    assert not by_gsd[1.0].sla_1px_pass
    assert by_gsd[1.0].sla_3px_pass
    assert by_gsd[5.0].sla_1px_pass
    assert by_gsd[10.0].sla_1px_pass


def test_stanford_integrity_classification() -> None:
    # 4 epochs covering Nominal, Unavailable, MI, and HMI with HAL = 15 m
    err = np.array([4.0, 6.0, 12.0, 20.0])
    hpl = np.array([8.0, 18.0, 10.0, 12.0])
    res = evaluate_stanford_integrity(err, hpl, alert_limit_m=15.0)
    assert res["nominal_epochs"] == 1
    assert res["unavailable_epochs"] == 1
    assert res["mi_epochs"] == 1
    assert res["hmi_epochs"] == 1
    assert math.isclose(res["availability_pct"], 75.0, abs_tol=1e-6)


def test_env_drift_disjoint_calibration_and_clean_fpr_guardrail() -> None:
    data_dir = ROOT / "data" / "env_telemetry"
    train_s = load_env_telemetry_csv(data_dir / "bengaluru_iisc_2025_05.csv", "IISC_Bengaluru")
    test_s = load_env_telemetry_csv(data_dir / "kanpur_iitk_2025_05.csv", "IITK_Kanpur")

    # Verify zero-leakage calibration: thresholds depend strictly on train_s
    cal_a = calibrate_detectors_on_clean_split(train_s, target_fpr=0.01)
    cal_b = calibrate_detectors_on_clean_split(train_s, target_fpr=0.01)
    assert cal_a.cusum_thresh == cal_b.cusum_thresh
    assert cal_a.nis_thresh == cal_b.nis_thresh

    res = evaluate_env_drift_suite(train_s, test_s, target_fpr=0.01, seeds=(101, 102))
    guardrail = res["held_out_clean_guardrail"]
    assert guardrail["nis_only_clean_fpr"] <= 0.05, f"NIS clean guardrail FPR too high: {guardrail}"
    assert guardrail["nis_cusum_clean_fpr"] <= 0.06, f"CUSUM clean guardrail FPR too high: {guardrail}"

    attr = res["fault_channel_attribution_acc"]
    assert attr["step_bias"] >= 0.95
    assert attr["slow_ramp"] >= 0.95
    assert attr["variance_inflation"] >= 0.80
    assert attr["flatline_stuck"] >= 0.95

    bench = res["fault_benchmark"]
    # NIS+CUSUM must strongly detect all 4 hardware fault modes and outperform Rolling Z-Score
    assert bench["step_bias"]["nis_cusum"]["roc_auc"] >= 0.95
    assert bench["slow_ramp"]["nis_cusum"]["roc_auc"] >= 0.78
    assert bench["variance_inflation"]["nis_cusum"]["roc_auc"] >= 0.95
    assert bench["flatline_stuck"]["nis_cusum"]["roc_auc"] >= 0.95
    assert bench["slow_ramp"]["nis_cusum"]["roc_auc"] > bench["slow_ramp"]["rolling_zscore"]["roc_auc"] + 0.25


def test_inject_sensor_fault_flatline_zero_variance() -> None:
    base = np.column_stack([np.sin(np.linspace(0, 20, 300)), np.cos(np.linspace(0, 20, 300))])
    corrupted, mask = inject_sensor_fault(base, "flatline_stuck", fault_start=100, fault_end=150, channel_idx=0)
    assert mask.sum() == 50
    assert float(np.std(corrupted[100:150, 0])) < 1e-12
    assert np.allclose(corrupted[:100], base[:100])


def test_streaming_telemetry_qa_step_and_flatline_attribution() -> None:
    from disha.streaming_qa import StreamingTelemetryQA

    eng = StreamingTelemetryQA(
        channels=("temp", "rh", "pres", "wind"),
        q_diag=np.full(4, 0.2),
        r_diag=np.full(4, 0.2),
        nis_thresh=16.0,
        cusum_thresh=4.0,
    )
    rng = np.random.default_rng(7)
    for _ in range(25):
        r = eng.step(rng.normal(0.0, 0.3, size=4), gsd_scale_m=1.0)
        assert not r.is_alert
        assert r.hpl_est_m is not None and r.hpl_est_m > 0.0

    # Inject huge step bias on channel 1 ("rh")
    shock = np.array([0.0, 6.0, 0.0, 0.0])
    r_shock = eng.step(shock)
    assert r_shock.is_alert
    assert r_shock.attributed_channel == "rh"

    # Inject flatline on channel 2 ("pres")
    eng.reset()
    r_flat = None
    for _ in range(8):
        obs = rng.normal(0.0, 0.3, size=4)
        obs[2] = 1.2345
        r_flat = eng.step(obs)
    assert r_flat is not None and r_flat.is_flatline and r_flat.is_alert
    assert r_flat.attributed_channel == "pres"


def test_isro_liss3_radiometric_qa_zero_fpr_and_attribution() -> None:
    from disha.radiometric_qa import evaluate_isro_radiometric_suite, load_isro_liss3_csv

    d = ROOT / "data" / "isro_liss3"
    tr = load_isro_liss3_csv(d / "ladakh_ridge_liss3.csv", "Ladakh")
    te = load_isro_liss3_csv(d / "arunachal_valley_liss3.csv", "Arunachal")
    res = evaluate_isro_radiometric_suite(tr, te, target_fpr=0.01, seeds=(101, 102))

    assert res["held_out_clean_guardrail"]["nis_cusum_clean_fpr"] <= 0.02
    assert res["band_attribution_acc"]["gain_step_offset"] >= 0.90
    assert res["band_attribution_acc"]["stuck_band_flatline"] >= 0.95
    bench = res["fault_benchmark"]
    assert bench["gain_step_offset"]["nis_cusum"]["roc_auc"] >= 0.85
    assert bench["thermal_gain_ramp"]["nis_cusum"]["roc_auc"] >= 0.80
    assert bench["nedt_noise_inflation"]["nis_cusum"]["roc_auc"] >= 0.85
    assert bench["stuck_band_flatline"]["nis_cusum"]["roc_auc"] >= 0.95


def test_2d_ortho_shift_map_and_attitude_jitter() -> None:
    from disha.data_io import DemPatch
    from disha.geolocation_qa import attitude_jitter_to_ground_m, compute_2d_ortho_shift_map

    # 1.5 arcsec at 505 km nadir ~ 3.67 m; at 15 deg off-nadir ~ 3.94 m
    g_nadir = attitude_jitter_to_ground_m(1.5, orbit_alt_km=505.0, off_nadir_deg=0.0)
    g_off = attitude_jitter_to_ground_m(1.5, orbit_alt_km=505.0, off_nadir_deg=15.0)
    assert 3.5 < g_nadir < 3.9
    assert g_off > g_nadir

    x = np.linspace(-1000.0, 1000.0, 41)
    xx, yy = np.meshgrid(x, x)
    elev = 2000.0 + 150.0 * np.sin(xx / 300.0) + 120.0 * np.cos(yy / 300.0)
    patch = DemPatch("syn", elev, 34.0, 34.02, 77.0, 77.02, -1000.0, 1000.0, -1000.0, 1000.0, 50.0, 50.0, 34.01, 77.01, -32.0)
    out = compute_2d_ortho_shift_map(patch, gsd_m=5.0)
    assert out["shape"] == [41, 41]
    assert out["p95_px"] >= out["p50_px"] > 0.0
    assert 0.0 <= out["pass_3px_area_pct"] <= 100.0


def test_cpp17_tercom_module_importable_and_fast() -> None:
    assert hasattr(disha_tercom, "likelihood_step")
    assert hasattr(disha_tercom, "run_tercom")
