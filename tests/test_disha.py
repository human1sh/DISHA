"""Unit tests for DISHA physics, navigation, and C++17 TERCOM parity."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "cpp" / "build"))

import disha_tercom  # noqa: E402
from disha.data_io import DemPatch, NavEphemeris  # noqa: E402
from disha.navigation import (  # noqa: E402
    compute_spoof_roc,
    detection_metrics,
    generate_canyon_flight,
    likelihood_step_numpy,
    run_closed_loop_disha,
    run_ekf_spoof_guard,
)
from disha.space_physics import compute_pdop, saastamoinen_ztd, satellite_az_el  # noqa: E402


def _synthetic_patch() -> DemPatch:
    x = np.linspace(-2000.0, 2000.0, 101)
    y = np.linspace(2000.0, -2000.0, 101)
    xx, yy = np.meshgrid(x, y)
    elev = 3500.0 + 180.0 * np.sin(xx / 450.0) + 140.0 * np.cos(yy / 520.0)
    return DemPatch(
        name="synthetic_test",
        elev=elev,
        lat_min=34.0,
        lat_max=34.04,
        lon_min=77.0,
        lon_max=77.04,
        e_min=-2000.0,
        e_max=2000.0,
        n_min=-2000.0,
        n_max=2000.0,
        dx=40.0,
        dy=40.0,
        center_lat=34.02,
        center_lon=77.02,
        geoid_n_m=-32.0,
    )


def test_saastamoinen_ztd_realistic_range() -> None:
    # Sea-level standard atmosphere ~2.3-2.5 m ZTD
    ztd = saastamoinen_ztd(lat_deg=28.0, h_m=0.0, pressure_hpa=1013.25, temp_k=288.15, rh_frac=0.5)
    assert 2.25 <= ztd <= 2.55


def test_pdop_requires_four_sats() -> None:
    assert np.isinf(compute_pdop(np.array([0.0, 90.0, 180.0]), np.array([30.0, 30.0, 30.0])))
    pdop = compute_pdop(np.array([0.0, 90.0, 180.0, 270.0, 45.0]), np.array([20.0, 20.0, 20.0, 20.0, 80.0]))
    assert 1.0 < pdop < 5.0


def test_ephemeris_propagation_shapes() -> None:
    eph = NavEphemeris(sys="G", prn="G01", sqrt_a=5153.6, e=0.01, i0=0.96, omega0=1.2, omega=0.5, m0=0.3, toe=0.0)
    az, el, sys_l = satellite_az_el([eph], 34.0, 77.0, 3500.0, 100.0)
    assert len(az) == len(el) == len(sys_l) == 1
    assert 0.0 <= az[0] < 360.0
    assert -90.0 <= el[0] <= 90.0


def test_ekf_detects_step_and_ramp_spoofing() -> None:
    patch = _synthetic_patch()
    for atk in ["step", "ramp", "jam"]:
        sc = generate_canyon_flight(patch, attack_type=atk, n_steps=220, attack_start=60, attack_end=170, seed=7)
        ekf = run_ekf_spoof_guard(sc)
        tpr, _fpr_all, lat = detection_metrics(sc.is_attacked, ekf["alert"])
        fpr_pre = float(np.mean(ekf["alert"][: sc.attack_start]))
        assert tpr >= 0.80, f"{atk} TPR too low: {tpr}"
        assert fpr_pre <= 0.05, f"{atk} pre-attack FPR too high: {fpr_pre}"
        assert 0 <= lat <= 30, f"{atk} latency too high: {lat}"


def test_cpp_likelihood_parity_exact() -> None:
    patch = _synthetic_patch()
    rng = np.random.default_rng(99)
    pe = rng.uniform(-1800.0, 1800.0, 400)
    pn = rng.uniform(-1800.0, 1800.0, 400)
    w_py = likelihood_step_numpy(patch, pe, pn, 180.0, 3680.0, 12.0)
    w_cpp = disha_tercom.likelihood_step(patch.elev, patch.e_min, patch.n_max, patch.dx, patch.dy, pe, pn, 180.0, 3680.0, 12.0)
    assert np.allclose(w_py, w_cpp, atol=1e-12, rtol=1e-12)


def test_closed_loop_disha_low_fpr() -> None:
    patch = _synthetic_patch()
    sc = generate_canyon_flight(patch, attack_type="step", n_steps=260, attack_start=70, attack_end=160, seed=11)
    cl = run_closed_loop_disha(patch, sc, n_particles=800, sigma_h=8.0, seed=11)
    tpr, fpr, lat = detection_metrics(sc.is_attacked, cl["alert"])
    assert tpr >= 0.90, f"closed-loop TPR too low: {tpr}"
    assert fpr <= 0.12, f"closed-loop full FPR too high: {fpr}"
    assert lat == 0
    score = np.nan_to_num(cl["nis"], nan=1e6) + cl["disp_err"]
    _, _, auc = compute_spoof_roc(sc.is_attacked, score)
    assert auc >= 0.92

