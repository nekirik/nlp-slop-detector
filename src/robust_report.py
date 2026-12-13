"""Устойчивость: перефразирование, правка human-текста LLM, не-веб тексты, короткие тексты."""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from report import best_threshold


def tpr_at(y, s, f=0.01):
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[fpr <= f].max())


def load(run, name):
    p = f"{run}/{name}_scores.parquet"
    if not os.path.exists(p):
        return None
    return pd.read_parquet(f"data/sets/{name}.parquet").merge(pd.read_parquet(p), on="id")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    val = pd.read_parquet("data/sets/val.parquet")[["id", "label"]]
    rows = []
    for run in a.runs:
        m = os.path.basename(run.rstrip("/"))
        v = val.merge(pd.read_parquet(f"{run}/val_scores.parquet"), on="id")
        thr = best_threshold(v.label.values, v.score.values)
        r = {"method": m}
        d = load(run, "r_paraphrase")
        if d is not None:
            h = d[d.label == 0]
            for tag, part in (("orig", d[d.generator.str.startswith("orig:")]),
                              ("para", d[d.generator.str.startswith("para:")])):
                x = pd.concat([h, part])
                r[f"auc_{tag}"] = roc_auc_score(x.label, x.score)
                r[f"tpr1_{tag}"] = tpr_at(x.label.values, x.score.values)
                r[f"recall_{tag}"] = float((part.score >= thr).mean())
        d = load(run, "r_edited")
        if d is not None:
            r["flag_human_orig"] = float((d[d.generator == "edited_source"].score >= thr).mean())
            r["flag_human_edited"] = float((d[d.generator.str.startswith("edited:")].score >= thr).mean())
            r["flag_llm"] = float((d[d.label == 1].score >= thr).mean())
        d = load(run, "r_nonweb")
        if d is not None:
            for k, g in d.groupby("kind"):
                r[f"auc_{k}"] = roc_auc_score(g.label, g.score)
        d = load(run, "r_short")
        if d is not None:
            for k, g in d.groupby("cut"):
                r[f"auc_cut{k}"] = roc_auc_score(g.label, g.score)
                r[f"prauc_cut{k}"] = average_precision_score(g.label, g.score)
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(df.round(3).T.to_string())


if __name__ == "__main__":
    main()
