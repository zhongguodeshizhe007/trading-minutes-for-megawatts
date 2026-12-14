# -*- coding: utf-8 -*-
"""
End-to-end deterministic execution driver:
  - Default: reuses cached 10 Hz physics tensors in data_processed/op_day_blocks.parquet
  - Pass --force-s01 to re-integrate raw 10 Hz DT-CARGO v2 CSV telemetry (set DT_CARGO_RAW_DIR)
  - Pass --with-enhanced to also execute Stage s07 (sensitivity sweeps & feeder complementarity)
  - Always runs mandatory pytest verification suite (T1-T8) at the end
"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
CFG = os.path.join(ROOT, "configs", "baseline.yaml")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from s01_audit_and_physics import run_s01
from s02_counterfactual_sync import run_s02
from s04_frontier_and_decomp import run_s04
from s05_cwept_grid_stats import run_s05
from s06_generate_figures_and_tables import run_s06


def main():
    t0 = time.time()
    force_s01 = "--force-s01" in sys.argv
    with_enhanced = "--with-enhanced" in sys.argv
    cached_blocks = os.path.join(ROOT, "data_processed", "op_day_blocks.parquet")

    print("=== PIPELINE START ===")
    if force_s01 or not os.path.exists(cached_blocks):
        run_s01(CFG)
    else:
        print(f"[run_all] Reusing cached 10 Hz physics blocks: {cached_blocks}")

    run_s02(CFG)
    run_s04(CFG)
    run_s05(CFG)
    run_s06(CFG)

    if with_enhanced:
        from s07_enhanced_experiments import main as run_s07
        run_s07()

    print("\n=== RUNNING MANDATORY PYTEST VERIFICATION (T1-T8) ===")
    subprocess.run(
        [sys.executable, "-m", "pytest", os.path.join(ROOT, "tests", "test_physics_and_math.py"), "-v"],
        check=True,
    )
    print(f"\n=== ALL STAGES & TESTS PASSED IN {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
