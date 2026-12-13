"""Метрики всех методов по всем наборам: evaluate.py организаторов, порог по F1 на val нашего корпуса."""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluate import evaluate  # noqa: E402


def best_threshold(y, s):
    qs = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 197)))
    return float(qs[int(np.argmax([f1_score(y, s >= t) for t in qs]))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="папки методов с *_scores.parquet")
    ap.add_argument("--sets", nargs="+", required=True, help="размеченные parquet: id, label, generator, lang, length")
    ap.add_argument("--thr_set", default="val", help="набор для подбора порога")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    sets = {os.path.basename(p).replace(".parquet", ""): pd.read_parquet(p) for p in a.sets}
    rows = []
    for run in a.runs:
        method = os.path.basename(run.rstrip("/"))
        thr_path = f"{run}/{a.thr_set}_scores.parquet"
        thr = None
        if os.path.exists(thr_path) and a.thr_set in sets:
            t = sets[a.thr_set][["id", "label"]].merge(pd.read_parquet(thr_path), on="id")
            thr = best_threshold(t.label.values, t.score.values)
        for name, lab in sets.items():
            p = f"{run}/{name}_scores.parquet"
            if not os.path.exists(p):
                continue
            sc = pd.read_parquet(p)
            sc["pred"] = (sc.score >= (thr if thr is not None else 0)).astype(int)
            labs = lab[["id", "label", "generator", "lang", "length"] +
                       [c for c in ("group_id", "generator_in_public") if c in lab]]
            labs = labs[labs.id.isin(sc.id)]
            if labs.label.nunique() < 2:
                continue
            res = evaluate(labs, sc, n_boot=200)
            json.dump(res, open(f"{run}/{name}_metrics.json", "w"), indent=1, ensure_ascii=False)
            rows.append({"method": method, "set": name, "n": res["n"], "pr_auc": res["pr_auc"],
                         "roc_auc": res["roc_auc"], "tpr@fpr1": res["tpr_at_fpr_1pct"], "f1": res["f1"],
                         "worst_gen_auc": res["worst_generator_roc_auc"],
                         "pr_auc_ci": "[{:.3f}, {:.3f}]".format(*res["pr_auc_ci95"])})
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
