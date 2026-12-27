#!/usr/bin/env python3
"""DISHA v3.1 — Sovereign ISRO Resourcesat-2 LISS-3 Radiometric Cal/Val Drift QA Runner."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from disha.radiometric_qa import (  # noqa: E402
    evaluate_isro_radiometric_suite,
    load_isro_liss3_csv,
    plot_isro_radiometric_qa,
)


def main() -> None:
    data_dir = ROOT / "data" / "isro_liss3"
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    tr = load_isro_liss3_csv(data_dir / "ladakh_ridge_liss3.csv", scene="ISRO_LISS3_Ladakh_Ridge")
    te = load_isro_liss3_csv(data_dir / "arunachal_valley_liss3.csv", scene="ISRO_LISS3_Arunachal_Valley")

    res = evaluate_isro_radiometric_suite(tr, te, target_fpr=0.01)
    plot_isro_radiometric_qa(res, out_dir / "fig13_isro_liss3_radiometric_qa.png")

    serializable = {k: v for k, v in res.items() if not k.startswith("_")}
    out_json = out_dir / "metrics_v31_radiometric_qa.json"
    out_json.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    print(f"Saved {out_json} and {out_dir / 'fig13_isro_liss3_radiometric_qa.png'}")
    print("  Held-out clean guardrail (LISS-3 Arunachal):", serializable["held_out_clean_guardrail"])
    print("  Band attribution acc:", serializable["band_attribution_acc"])
    for mode, dets in serializable["fault_benchmark"].items():
        print(
            f"  [{mode:20s}] AUC: NIS={dets['nis_only']['roc_auc']:.3f} | "
            f"NIS+CUSUM={dets['nis_cusum']['roc_auc']:.3f} | Z={dets['rolling_zscore']['roc_auc']:.3f} "
            f"(TPR={dets['nis_cusum']['tpr']:.3f}, FPR={dets['nis_cusum']['fpr']:.3f})"
        )


if __name__ == "__main__":
    main()
