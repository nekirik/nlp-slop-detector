"""Корпус: исходные human-страницы + их LLM-версии, балансировка длины, сплиты по доменам."""
import argparse
import glob
import hashlib
import json

import numpy as np
import pandas as pd

from build_jobs import GENERATORS
from textutil import lang_of

BINS = np.log([1, 300, 600, 1000, 1500, 2200, 3000, 4500, 7000, 12000, 1e9])


def split_of(domain):
    """train / val / test по хешу домена (80/10/10)."""
    k = int(hashlib.md5(domain.encode()).hexdigest(), 16) % 10
    return "test" if k == 9 else "val" if k == 8 else "train"


def first_heading(text):
    line = text.lstrip().split("\n", 1)[0]
    return line if line.startswith("#") else None


def normalize_heading(text, src_title, rng):
    """Выравниваем долю документов с заголовком в первой строке между классами."""
    head = first_heading(text)
    if head is not None:
        if rng.random() < 0.5:
            return text.lstrip()[len(head):].lstrip("\n")
        return text
    if src_title and rng.random() < 0.5:
        return f"{src_title}\n\n{text}"
    return text


def length_balance(df, seed):
    """Прореживаем класс-избыток в каждом (язык, бин длины), чтобы доля LLM была одинаковой по бинам."""
    rng = np.random.default_rng(seed)
    df = df.assign(len_bin=np.digitize(np.log(df.length.clip(lower=1)), BINS))
    keep = []
    for _, g in df.groupby(["lang", "len_bin"]):
        h, m = g[g.label == 0], g[g.label == 1]
        k = min(len(h), len(m))
        if k == 0:
            continue
        keep += list(rng.choice(h.index, k, replace=False)) + list(rng.choice(m.index, k, replace=False))
    return df.loc[sorted(keep)].drop(columns="len_bin")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--gen_glob", required=True)
    ap.add_argument("--extra_human", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--out_unbalanced", required=True)
    a = ap.parse_args()

    jobs = pd.read_parquet(a.jobs)
    gen = pd.concat([pd.read_parquet(p) for p in glob.glob(a.gen_glob)], ignore_index=True)
    gen = gen[(gen.gen_text.str.len() >= 50) & (gen.finish != "length") | (gen.gen_text.str.len() >= 1500)]
    llm = pd.DataFrame({
        "src_id": gen.src_id, "text": gen.gen_text, "label": 1, "generator": gen.generator,
        "family": gen.generator.map(lambda g: GENERATORS[g]["family"]), "task": gen.task,
        "domain": gen.domain, "year": gen.year,
    })
    hum = pd.DataFrame({
        "src_id": jobs.src_id, "text": jobs.text, "label": 0, "generator": "human", "family": "human",
        "task": "source", "domain": jobs.domain, "year": jobs.year,
    })
    df = pd.concat([hum, llm], ignore_index=True)
    titles = {sid: first_heading(t) for sid, t in zip(jobs.src_id, jobs.text)}
    rng_h = np.random.default_rng(a.seed + 1)
    df["text"] = [normalize_heading(t, titles.get(sid) if lab == 1 else None, rng_h)
                  for t, sid, lab in zip(df.text, df.src_id, df.label)]
    df = df[df.text.str.len() >= 30]
    df["lang"] = df.text.map(lang_of)
    df["length"] = df.text.str.len()
    df["id"] = [hashlib.md5(f"{s}|{g}|{t[:200]}".encode()).hexdigest()[:16]
                for s, g, t in zip(df.src_id, df.generator, df.text)]
    df = df.drop_duplicates("text").drop_duplicates("id").reset_index(drop=True)

    df["split"] = df.domain.map(split_of)
    df.to_parquet(a.out_unbalanced, index=False)

    bal = length_balance(df, a.seed)
    if a.extra_human:
        ex = pd.read_parquet(a.extra_human)
        ex = pd.DataFrame({"src_id": ex.src_id, "text": ex.text, "label": 0, "generator": "human",
                           "family": "human", "task": "extra", "domain": ex.domain, "year": ex.year})
        ex["lang"] = ex.text.map(lang_of)
        ex["length"] = ex.text.str.len()
        ex["id"] = [hashlib.md5(f"{s}|extra".encode()).hexdigest()[:16] for s in ex.src_id]
        ex["split"] = ex.domain.map(split_of)
        bal = pd.concat([bal, ex[~ex.text.isin(bal.text)]], ignore_index=True)
    bal.to_parquet(a.out, index=False)
    stats = {
        "unbalanced": {"n": len(df), "n_llm": int(df.label.sum())},
        "balanced": {"n": len(bal), "n_llm": int(bal.label.sum())},
        "by_split": bal.groupby(["split", "label"]).size().unstack().to_dict(),
        "by_generator": bal.generator.value_counts().to_dict(),
        "by_lang": bal.groupby(["lang", "label"]).size().unstack(fill_value=0).to_dict(),
        "by_task": bal[bal.label == 1].task.value_counts().to_dict(),
        "median_len": bal.groupby("label").length.median().to_dict(),
    }
    print(json.dumps(stats, indent=1, default=str))


if __name__ == "__main__":
    main()
