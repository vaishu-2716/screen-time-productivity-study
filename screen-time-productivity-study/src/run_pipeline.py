"""
One-command pipeline runner.

    python src/run_pipeline.py

Flow:
    1. generate_data -> self-tracked daily log (~74 days)
    2. prepare_data  -> cleaned, lagged, analysis-ready table
    3. analysis      -> correlation + regression (printed headline)
    4. build_report  -> reports/report.png + reports/findings.md
"""

from __future__ import annotations

import time

import analysis
import build_report
import config as cfg
import generate_data
import pandas as pd
import prepare_data


def main() -> None:
    t0 = time.time()
    print("=" * 64)
    print("Screen Time vs Productivity — statistical study")
    print("=" * 64)

    print("\n[1/4] Generating self-tracked log ...")
    generate_data.main()

    print("\n[2/4] Preparing (clean + lag features) ...")
    prepare_data.main()

    df = pd.read_csv(cfg.CLEAN_CSV, parse_dates=["date"])
    insights = analysis.build_all(df)

    print("\n[3/4] Analysis ...")
    analysis._print_headline(insights)

    print("\n[4/4] Building one-page report ...")
    build_report.build(df, insights)
    build_report.write_findings(df, insights)

    print("\n" + "=" * 64)
    print(f"Done in {time.time() - t0:.1f}s. Artifacts:")
    print(f"  raw    : {cfg.RAW_LOG_CSV.relative_to(cfg.ROOT)}")
    print(f"  clean  : {cfg.CLEAN_CSV.relative_to(cfg.ROOT)}")
    print(f"  report : {cfg.REPORT_PNG.relative_to(cfg.ROOT)}")
    print(f"  written: {cfg.FINDINGS_MD.relative_to(cfg.ROOT)}")
    print("=" * 64)


if __name__ == "__main__":
    main()
