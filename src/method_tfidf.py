"""Бейзлайн организаторов (символьный TF-IDF + LR), обученный на нашем корпусе."""
import argparse
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

MAX_CHARS = 10000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--eval", nargs="+", required=True)
    ap.add_argument("--exclude_generator", default="")
    ap.add_argument("--save", default="", help="путь для pickle модели")
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    df = pd.read_parquet(a.train)
    tr = df[df.split == "train"]
    if a.exclude_generator:
        tr = tr[tr.generator != a.exclude_generator]
    pipe = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=300000,
                                         sublinear_tf=True, min_df=3),
                         LogisticRegression(C=4, max_iter=2000, class_weight="balanced"))
    pipe.fit(tr.text.str[:MAX_CHARS], tr.label)
    if a.save:
        pickle.dump(pipe, open(a.save, "wb"))
    for path in a.eval:
        ev = pd.read_parquet(path)
        name = os.path.basename(path).replace(".parquet", "")
        s = pipe.decision_function(ev.text.str[:MAX_CHARS])
        pd.DataFrame({"id": ev.id, "score": s}).to_parquet(f"{a.out_dir}/{name}_scores.parquet", index=False)
        print(name, len(ev))


if __name__ == "__main__":
    main()
