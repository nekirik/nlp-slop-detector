"""Признаки LM-пары и стилометрии для набора текстов в parquet."""
import argparse
import time

import numpy as np
import pandas as pd

from lmfeat import FEATS, PairScorer
from stylo import STYLO, stylo_matrix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--observer", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--performer", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--prefix", default="q15")
    ap.add_argument("--chunk", type=int, default=0, help="размер куска; >0 — считаем кусками с повтором")
    ap.add_argument("--part", type=int, default=-1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    df = pd.read_parquet(a.data)
    if a.part >= 0:
        df = df.iloc[a.part * a.chunk:(a.part + 1) * a.chunk].reset_index(drop=True)
    t0 = time.time()
    sc = PairScorer(a.observer, a.performer, a.max_tokens, a.batch_size)
    lm = sc.score(df.text.tolist(), log_every=50)
    print("lm features", len(df), f"{time.time() - t0:.0f}s")
    st = stylo_matrix(df.text.tolist())
    out = pd.DataFrame(lm, columns=[f"{a.prefix}_{f}" for f in FEATS])
    out = pd.concat([df[["id"]].reset_index(drop=True), out, pd.DataFrame(st, columns=STYLO)], axis=1)
    out.to_parquet(a.out, index=False)
    if "label" in df:
        from sklearn.metrics import roc_auc_score
        y = df.label.values
        for c in out.columns[1:]:
            v = np.nan_to_num(out[c].values)
            auc = roc_auc_score(y, v)
            print(f"{c:20s} auc={max(auc, 1 - auc):.3f}{'' if auc >= 0.5 else ' (neg)'}")


if __name__ == "__main__":
    main()
