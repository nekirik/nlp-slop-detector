"""Склейка OOF-скоров public_f*_scores.parquet в public_scores.parquet."""
import glob
import sys

import pandas as pd

for run in sys.argv[1:]:
    parts = sorted(glob.glob(f"{run}/public_f*_scores.parquet"))
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    df.to_parquet(f"{run}/public_scores.parquet", index=False)
    print(run, len(parts), len(df))
