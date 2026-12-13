"""Детектор на признаках: LightGBM по признакам LM-пары и стилометрии; zero-shot Binoculars отдельно."""
import argparse
import os

import lightgbm as lgb
import numpy as np
import pandas as pd


def load(feat_dir, name, cols=None):
    f = pd.read_parquet(f"{feat_dir}/{name}.parquet")
    return f if cols is None else f[["id"] + cols]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="корпус с split")
    ap.add_argument("--feat_dir", required=True, help="папка с признаками <set>.parquet")
    ap.add_argument("--eval", nargs="+", required=True, help="имена наборов в feat_dir")
    ap.add_argument("--subset", default="all", choices=["all", "lm", "stylo"])
    ap.add_argument("--exclude_generator", default="")
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    corpus = pd.read_parquet(a.train)[["id", "label", "split", "generator"]]
    feats = load(a.feat_dir, "corpus")
    cols = [c for c in feats.columns if c != "id"]
    if a.subset == "lm":
        cols = [c for c in cols if c.startswith("q")]
    elif a.subset == "stylo":
        cols = [c for c in cols if not c.startswith("q")]
    d = corpus.merge(feats, on="id")
    tr, va = d[d.split == "train"], d[d.split == "val"]
    if a.exclude_generator:
        tr = tr[tr.generator != a.exclude_generator]
    params = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_child_samples=30,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=0, num_threads=8)
    m = lgb.train(params, lgb.Dataset(tr[cols], tr.label), 3000, valid_sets=[lgb.Dataset(va[cols], va.label)],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    print("best_iter", m.best_iteration)
    imp = pd.Series(m.feature_importance("gain"), cols).sort_values(ascending=False)
    imp.to_csv(f"{a.out_dir}/importance.csv")
    m.save_model(f"{a.out_dir}/model.txt", num_iteration=m.best_iteration)
    print(imp.head(12).round(0).to_dict())
    for name in a.eval:
        f = load(a.feat_dir, name)
        s = m.predict(f[cols], num_iteration=m.best_iteration, raw_score=True)
        pd.DataFrame({"id": f.id, "score": s}).to_parquet(f"{a.out_dir}/{name}_scores.parquet", index=False)
        if "q15_bino" in f:
            bdir = a.out_dir.rstrip("/") + "_bino0"
            os.makedirs(bdir, exist_ok=True)
            pd.DataFrame({"id": f.id, "score": -f["q15_bino"].values}).to_parquet(
                f"{bdir}/{name}_scores.parquet", index=False)


if __name__ == "__main__":
    main()
