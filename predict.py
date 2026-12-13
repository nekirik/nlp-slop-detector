"""Разметка: JSONL {id, text} -> CSV id,score,pred. Ансамбль из конфига models/ensemble.json."""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))


def run_classifier(cfg, texts):
    from train_enc import predict
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    path = os.path.join(ROOT, cfg["path"])
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "right"
    dtype = torch.bfloat16 if cfg.get("bf16") else torch.float32
    model = AutoModelForSequenceClassification.from_pretrained(path, torch_dtype=dtype).cuda().eval()
    s = predict(model, tok, texts, cfg["max_len"], cfg.get("bs", 32))
    del model
    torch.cuda.empty_cache()
    return s


def run_features(cfg, texts):
    import lightgbm as lgb

    from lmfeat import FEATS, PairScorer
    from stylo import STYLO, stylo_matrix

    observer = os.path.join(ROOT, "models", "qwen-base")
    performer = os.path.join(ROOT, "models", "qwen-instruct")
    sc = PairScorer(observer if os.path.isdir(observer) else cfg["observer"],
                    performer if os.path.isdir(performer) else cfg["performer"],
                    cfg.get("max_tokens", 1024), cfg.get("bs", 16))
    lm = sc.score(texts)
    del sc
    torch.cuda.empty_cache()
    st = stylo_matrix(texts)
    f = pd.DataFrame(np.hstack([lm, st]), columns=[f"{cfg['prefix']}_{c}" for c in FEATS] + STYLO)
    m = lgb.Booster(model_file=os.path.join(ROOT, cfg["path"]))
    return m.predict(f[m.feature_name()], raw_score=True)


def run_tfidf(cfg, texts):
    import pickle

    pipe = pickle.load(open(os.path.join(ROOT, cfg["path"]), "rb"))
    return pipe.decision_function([t[:10000] for t in texts])


RUNNERS = {"classifier": run_classifier, "features": run_features, "tfidf": run_tfidf}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--config", default=os.path.join(ROOT, "models", "ensemble.json"))
    a = ap.parse_args()

    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    cfg = json.load(open(a.config))
    df = pd.read_json(a.input, lines=True, dtype={"id": str})
    texts = [str(t) if isinstance(t, str) and t.strip() else "." for t in df.text]
    z = np.zeros(len(df))
    for comp in cfg["components"]:
        s = RUNNERS[comp["kind"]](comp, texts)
        z += comp["weight"] * (s - comp["mean"]) / comp["std"]
        print(f"{comp['name']}: {time.time() - t0:.0f}s", file=sys.stderr)
    z = np.nan_to_num(np.round(z + cfg.get("bias", 0.0), 4), nan=0.0, posinf=50.0, neginf=-50.0)
    pd.DataFrame({"id": df.id, "score": z, "pred": (z >= cfg["threshold"]).astype(int)}).to_csv(a.output,
                                                                                              index=False)
    print(f"done {len(df)} docs in {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
