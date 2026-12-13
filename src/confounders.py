"""Конфаундеры: ROC-AUC класса по одному признаку (длина, разметка, язык) до и после балансировки."""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

from stylo import STYLO, stylo_matrix

SINGLE = ["log_len", "md_head", "md_bullet", "md_bold", "md_table", "emdash", "n_lines", "empty_lines"]


def auc(y, s):
    a = roc_auc_score(y, s)
    return round(max(a, 1 - a), 3)


def report(df):
    st = pd.DataFrame(stylo_matrix(df.text.tolist()), columns=STYLO)
    y = df.label.values
    out = {c: auc(y, st[c].values) for c in SINGLE}
    out["lang_ru"] = auc(y, (df.lang == "ru").values.astype(float))
    fmt = st[["log_len", "md_head", "md_bullet", "md_bold", "md_table", "n_lines", "empty_lines"]].values
    p = cross_val_predict(LogisticRegression(max_iter=2000), fmt, y, cv=5, method="decision_function")
    out["length+format LR (5-fold)"] = auc(y, p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {}
    for p in a.sets:
        df = pd.read_parquet(p)
        if "task" in df:
            df = df[df.task != "extra"]
        res[p] = report(df.sample(min(len(df), 12000), random_state=0))
        print(p, json.dumps(res[p]))
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
