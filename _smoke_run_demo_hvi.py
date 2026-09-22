"""Synthetic smoke test for expt/run_demo.py HVI logic (not part of the repo)."""
import os
import shutil
import sys
import tempfile

os.environ.setdefault("AG0", "dummy-for-smoke-test")

EXPT_DIR = r"d:\promptMOOC\expt"
sys.path.insert(0, EXPT_DIR)
sys.path.insert(0, r"d:\promptMOOC\src")

import numpy as np
import pandas as pd

import run_demo as rd


def make_run(dirpath, seed, n=20):
    os.makedirs(dirpath, exist_ok=True)
    rng = np.random.default_rng(seed)
    for step in range(0, 3):  # steps 0,1,2
        n_rows = n
        rows = []
        for _ in range(n_rows):
            # higher step -> better predictions (MAE shrinks, accuracy grows)
            rows.append({
                "gt_anger": int(rng.integers(0, 4)),
                "pred_anger": int(rng.integers(0, 4)),
                "gt_fear": int(rng.integers(0, 4)),
                "pred_fear": int(rng.integers(0, 4)),
            })
        df = pd.DataFrame(rows)
        # bias preds toward gt as step increases
        for c in ("pred_anger", "pred_fear"):
            task = c[len("pred_"):]
            df[c] = (df[c] + df["gt_" + task] * step) % 4
        df.to_parquet(os.path.join(dirpath, f"eval_step_{step}.parquet"), index=False)


def main():
    base = tempfile.mkdtemp(prefix="run_demo_hvi_smoke_")
    try:
        run_dirs = []
        for i, seed in enumerate([7, 42], start=1):
            d = os.path.join(base, f"run_{i}", "run")
            make_run(d, seed)
            run_dirs.append(d)

        hvi = rd.compute_dataset_hvi(
            run_dirs=run_dirs,
            dataset_name="BRIGHTER",
            task_names=["anger", "fear"],
            max_step=2,
        )
        print("metrics with HVI:", sorted(hvi.keys()))
        for mname, hv_df in hvi.items():
            vals = hv_df["HV"].tolist()
            mono = all(b >= a - 1e-12 for a, b in zip(vals, vals[1:]))
            print(f"  {mname}: steps={hv_df['step'].tolist()} HV={vals} monotone={mono}")
            assert mono, f"{mname} HV not monotone: {vals}"

        rd.print_hvi_summary("BRIGHTER", ["anger", "fear"], run_dirs, hvi)
        print("\nSMOKE TEST PASSED")
    finally:
        shutil.rmtree(base, ignore_errors=True)


if __name__ == "__main__":
    main()
