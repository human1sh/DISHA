#!/usr/bin/env python3
"""DISHA v3.0 — Environmental / Carbon-MRV Telemetry Drift-QA Benchmark Runner.

Calibrates EKF + NIS + CUSUM and Rolling Z-Score thresholds strictly on real
IISc Bengaluru hourly station telemetry (May 2025, 744 h) and evaluates frozen
thresholds on held-out IIT Kanpur hourly station telemetry (May 2025, 744 h)
across step_bias, slow_ramp, variance_inflation, and flatline_stuck faults.

Outputs:
  - outputs/metrics_v3_env_drift_qa.json
  - outputs/fig8_env_drift_qa.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from disha.env_drift_qa import (  # noqa: E402
    evaluate_env_drift_suite,
    load_env_telemetry_csv,
    plot_env_drift_qa,
)


def main() -> None:
    data_dir = ROOT / "data" / "env_telemetry"
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_s = load_env_telemetry_csv(data_dir / "bengaluru_iisc_2025_05.csv", station="IISC_Bengaluru_2025_05")
    test_s = load_env_telemetry_csv(data_dir / "kanpur_iitk_2025_05.csv", station="IITK_Kanpur_2025_05")

    res = evaluate_env_drift_suite(train_s, test_s, target_fpr=0.01)
    plot_env_drift_qa(res, out_dir / "fig8_env_drift_qa.png")

    serializable = {k: v for k, v in res.items() if not k.startswith("_")}
    serializable["schema_version"] = "3.0"
    serializable["data_source"] = "Real hourly station meteorological telemetry (Open-Meteo ERA5 archive, May 2025)"

    out_json = out_dir / "metrics_v3_env_drift_qa.json"
    out_json.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    print(f"Saved {out_json} and {out_dir / 'fig8_env_drift_qa.png'}")
    print(f"  Held-out clean guardrail (IIT Kanpur): {serializable['held_out_clean_guardrail']}")
    for mode, dets in serializable["fault_benchmark"].items():
        nis_a = dets["nis_only"]["roc_auc"]
        cus_a = dets["nis_cusum"]["roc_auc"]
        z_a = dets["rolling_zscore"]["roc_auc"]
        print(
            f"  [{mode:18s}] AUC: NIS={nis_a:.3f} | NIS+CUSUM={cus_a:.3f} | Z-Score={z_a:.3f} "
            f"(CUSUM TPR={dets['nis_cusum']['tpr']:.3f}, FPR={dets['nis_cusum']['fpr']:.3f}, "
            f"lat={dets['nis_cusum']['median_latency_hr']}h)"
        )


if __name__ == "__main__":
    main()
