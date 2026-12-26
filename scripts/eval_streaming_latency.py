#!/usr/bin/env python3
"""Benchmark per-epoch streaming latency (µs/sample, kHz throughput) of StreamingTelemetryQA."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from disha.env_drift_qa import DEFAULT_CHANNELS, _estimate_station_kf_params, load_env_telemetry_csv  # noqa: E402
from disha.streaming_qa import StreamingTelemetryQA  # noqa: E402


def main() -> None:
    data_path = ROOT / "data" / "env_telemetry" / "kanpur_iitk_2025_05.csv"
    series = load_env_telemetry_csv(data_path, station="IITK_Kanpur_2025_05")
    cal_mean, cal_std, _diurnal, q_diag, r_diag, cross_w, cross_v = _estimate_station_kf_params(series.values[:240])
    z_all = (series.values - cal_mean) / np.maximum(cal_std, 1e-6)

    engine = StreamingTelemetryQA(
        channels=DEFAULT_CHANNELS,
        q_diag=q_diag,
        r_diag=r_diag,
        nis_thresh=21.877,
        cusum_thresh=3.5,
        cross_weights=cross_w,
        cross_var=cross_v,
    )

    # Warmup
    for row in z_all[:100]:
        engine.step(row)
    engine.reset()

    n_iters = 5
    lat_us = []
    t_total0 = time.perf_counter()
    for _ in range(n_iters):
        engine.reset()
        for row in z_all:
            t0 = time.perf_counter()
            engine.step(row, gsd_scale_m=1.0)
            lat_us.append((time.perf_counter() - t0) * 1e6)
    total_s = time.perf_counter() - t_total0
    n_samples = n_iters * len(z_all)
    arr = np.asarray(lat_us, dtype=np.float64)

    payload = {
        "schema_version": "3.0",
        "engine": "StreamingTelemetryQA (Python O(D) EKF + NIS + Leaky CUSUM + Flatline + Attribution)",
        "n_channels": len(DEFAULT_CHANNELS),
        "n_samples_benchmarked": n_samples,
        "latency_p50_us": round(float(np.percentile(arr, 50)), 2),
        "latency_p95_us": round(float(np.percentile(arr, 95)), 2),
        "latency_p99_us": round(float(np.percentile(arr, 99)), 2),
        "throughput_khz": round(float((n_samples / max(total_s, 1e-9)) / 1000.0), 2),
    }
    out_json = ROOT / "outputs" / "metrics_v3_streaming_latency.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"Saved -> {out_json}")


if __name__ == "__main__":
    main()
