"""Корпус + public без фолда k (train) и public фолда k (eval) для OOF-оценки."""
import argparse

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--public_weight", type=int, default=2, help="во сколько раз дублировать public в train")
    ap.add_argument("--no_corpus", action="store_true")
    a = ap.parse_args()
    c = pd.read_parquet("data/corpus.parquet")
    p = pd.read_parquet("data/public.parquet").merge(pd.read_parquet("data/public_folds.parquet"), on="id")
    p["split"] = "train"
    p["src_id"] = p.id
    p["family"] = p.generator
    p["task"] = "public"
    tr = p[p.fold != a.fold].drop(columns=["fold", "url"])
    ev = p[p.fold == a.fold].drop(columns=["fold", "url"])
    if a.no_corpus:
        tr.to_parquet(f"data/sets/pubonly_f{a.fold}.parquet", index=False)
        return
    out = pd.concat([c] + [tr] * a.public_weight, ignore_index=True)
    out.to_parquet(f"data/sets/corpus_pub_f{a.fold}.parquet", index=False)
    ev.to_parquet(f"data/sets/public_f{a.fold}.parquet", index=False)
    print(a.fold, len(out), len(ev))


if __name__ == "__main__":
    main()
