"""Ансамбль по OOF-скорам public: стандартизация, веса логрегрессией, порог по F1; вложенная оценка по фолдам."""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score

COMPONENTS = {
    "xlmr": {"kind": "classifier", "path": "models/xlmr", "max_len": 512, "bs": 32},
    "tfidf": {"kind": "tfidf", "path": "models/tfidf.pkl"},
    "feat": {"kind": "features", "path": "models/feat.txt", "observer": "Qwen/Qwen2.5-1.5B",
             "performer": "Qwen/Qwen2.5-1.5B-Instruct", "prefix": "q15", "max_tokens": 1024, "bs": 16},
}


def best_threshold(y, s):
    qs = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 197)))
    return float(qs[int(np.argmax([f1_score(y, s >= t) for t in qs]))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="name=dir с public_scores.parquet (OOF)")
    ap.add_argument("--out", default="models/ensemble.json")
    ap.add_argument("--oof_out", default="runs/m/ensemble")
    a = ap.parse_args()

    pub = pd.read_parquet("data/public.parquet")[["id", "label"]].merge(pd.read_parquet("data/public_folds.parquet"),
                                                                       on="id")
    names = []
    for spec in a.runs:
        name, d = spec.split("=")
        pub = pub.merge(pd.read_parquet(f"{d}/public_scores.parquet").rename(columns={"score": name}), on="id")
        names.append(name)
    stats = {n: (float(pub[n].mean()), float(pub[n].std())) for n in names}
    X = np.stack([(pub[n] - stats[n][0]) / stats[n][1] for n in names], 1)
    y = pub.label.values

    oof = np.zeros(len(pub))
    for k in sorted(pub.fold.unique()):
        tr, te = pub.fold != k, pub.fold == k
        lr = LogisticRegression(C=1.0).fit(X[tr], y[tr])
        oof[te] = lr.decision_function(X[te])
    lr = LogisticRegression(C=1.0).fit(X, y)
    thr = best_threshold(y, oof)
    print("weights", dict(zip(names, lr.coef_[0].round(3))), "bias", round(lr.intercept_[0], 3))
    print("nested OOF pr_auc", round(average_precision_score(y, oof), 4), "thr", round(thr, 3))
    for n in names:
        print(f"  {n:8s} pr_auc {average_precision_score(y, pub[n]):.4f}")

    os.makedirs(a.oof_out, exist_ok=True)
    pd.DataFrame({"id": pub.id, "score": oof}).to_parquet(f"{a.oof_out}/public_scores.parquet", index=False)
    comps = []
    for n, w in zip(names, lr.coef_[0]):
        base = n.split("_")[0]
        comps.append({"name": n, **COMPONENTS[base], "weight": float(w), "mean": stats[n][0], "std": stats[n][1]})
    cfg = {"components": comps, "bias": float(lr.intercept_[0]), "threshold": thr}
    json.dump(cfg, open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
