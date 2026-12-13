"""Задания генерации: источники из CC до 2022 года, генератор и тип генерации на каждый."""
import argparse
import hashlib

import numpy as np
import pandas as pd

from prompts import assign

GENERATORS = {
    "Qwen2.5-7B-Instruct": {"model": "Qwen/Qwen2.5-7B-Instruct", "family": "qwen"},
    "Llama-3.1-8B-Instruct": {"model": "unsloth/Llama-3.1-8B-Instruct", "family": "llama"},
    "gemma-2-9b-it": {"model": "unsloth/gemma-2-9b-it", "family": "gemma", "no_system": True},
    "Mistral-Nemo-Instruct-2407": {"model": "unsloth/Mistral-Nemo-Instruct-2407", "family": "mistral",
                                   "no_system": True},
    "GigaChat3-10B-A1.8B": {"model": "ai-sage/GigaChat3-10B-A1.8B", "family": "gigachat"},
    "YandexGPT-5-Lite-8B-instruct": {"model": "yandex/YandexGPT-5-Lite-8B-instruct", "family": "yandex",
                                     "no_system": True},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cc", nargs="+", required=True)
    ap.add_argument("--n_en", type=int, default=6000)
    ap.add_argument("--n_ru", type=int, default=4200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    df = pd.concat([pd.read_parquet(p) for p in a.cc], ignore_index=True)
    df = df[df.length.between(300, 50000)].drop_duplicates("text").drop_duplicates("url")
    df = df.groupby("domain", group_keys=False).head(3)
    parts = []
    for lang, n in (("en", a.n_en), ("ru", a.n_ru)):
        pool = df[(df.lang == lang) & (df.lid == lang)]
        parts.append(pool.sample(min(n, len(pool)), random_state=a.seed))
    src = pd.concat(parts).sample(frac=1, random_state=a.seed).reset_index(drop=True)
    src["src_id"] = [hashlib.md5(u.encode()).hexdigest()[:16] for u in src.url]
    names = list(GENERATORS)
    src["generator"] = [names[i % len(names)] for i in range(len(src))]
    src["task"] = assign(len(src), a.seed)
    src.to_parquet(a.out, index=False)
    rest = df[~df.url.isin(src.url)]
    extra = pd.concat([rest[~rest.lid.isin(["en", "ru"])].sample(2500, random_state=a.seed),
                       rest[rest.lid.isin(["en", "ru"])].sample(2500, random_state=a.seed)])
    extra["src_id"] = [hashlib.md5(u.encode()).hexdigest()[:16] for u in extra.url]
    extra.to_parquet(a.out.replace(".parquet", "_extra_human.parquet"), index=False)
    print(len(src), src.lang.value_counts().to_dict(), src.task.value_counts().to_dict())
    print(src.groupby(["generator", "lang"]).size().unstack())
    print("median len", src.groupby("lang").length.median().to_dict(), "domains", src.domain.nunique(),
          "years", np.unique(src.year).tolist())


if __name__ == "__main__":
    main()
