"""Leave-one-generator-out: качество на подвыборке «все human + генератор g» с g в трейне и без него."""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def tpr_at(y, s, f=0.01):
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[fpr <= f].max())


def metrics(test, scores, g):
    d = test.merge(scores, on="id")
    d = d[(d.label == 0) | (d.generator == g)]
    y, s = d.label.values, d.score.values
    return roc_auc_score(y, s), average_precision_score(y, s), tpr_at(y, s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", required=True, help="имя метода: runs/m/<m> и runs/logo/<m>_<g>")
    ap.add_argument("--test", default="data/sets/test.parquet")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    test = pd.read_parquet(a.test)
    gens = sorted(g for g in test.generator.unique() if g != "human")
    rows = []
    for m in a.methods:
        full = f"runs/m/{m}/test_scores.parquet"
        for g in gens:
            lo = f"runs/logo/{m}_{g}/test_scores.parquet"
            if not (os.path.exists(full) and os.path.exists(lo)):
                continue
            a1, p1, t1 = metrics(test, pd.read_parquet(full), g)
            a0, p0, t0 = metrics(test, pd.read_parquet(lo), g)
            rows.append({"method": m, "held_out": g, "auc_seen": a1, "auc_unseen": a0, "pr_auc_seen": p1,
                         "pr_auc_unseen": p0, "tpr1_seen": t1, "tpr1_unseen": t0})
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    with pd.option_context("display.width", 220):
        print(df.round(3).to_string(index=False))
        print(df.groupby("method")[["auc_seen", "auc_unseen", "tpr1_seen", "tpr1_unseen"]].mean().round(3))


if __name__ == "__main__":
    main()
