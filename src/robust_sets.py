"""Размеченные наборы устойчивости: перефразирование, правка human-текста LLM, не-веб тексты, короткие тексты."""
import glob
import hashlib

import pandas as pd

from textutil import lang_of


def mk(ids, texts, labels, gens, extra=None):
    df = pd.DataFrame({"id": ids, "text": texts, "label": labels, "generator": gens})
    df["lang"] = df.text.map(lang_of)
    df["length"] = df.text.str.len()
    if extra is not None:
        for k, v in extra.items():
            df[k] = list(v)
    return df[df.length >= 30].drop_duplicates("id")


def hid(*parts):
    return hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:16]


def main():
    jobs = pd.read_parquet("data/robust_jobs.parquet")
    gen = pd.concat([pd.read_parquet(p) for p in glob.glob("data/robust_gen/*.parquet")], ignore_index=True)
    gen = gen[gen.gen_text.str.len() >= 50]
    test = pd.read_parquet("data/sets/test.parquet")
    hum = test[test.label == 0]

    p = gen[gen.set == "paraphrase"]
    para = mk([hid(s, "para") for s in p.src_id], p.gen_text, 1, "para:" + p.orig_generator)
    orig = test[test.label == 1]
    para_set = pd.concat([hum[para.columns], para, orig[para.columns].assign(generator="orig:" + orig.generator)])
    para_set.to_parquet("data/sets/r_paraphrase.parquet", index=False)

    e = gen[gen.set == "edited_human"]
    src = jobs.set_index("src_id").text
    edited = mk([hid(s, "edit") for s in e.src_id], e.gen_text, 0, "edited:" + e.generator,
                {"orig_id": e.src_id})
    original = mk([hid(s, "orig") for s in e.src_id], [src[s] for s in e.src_id], 0, "edited_source",
                  {"orig_id": e.src_id})
    pd.concat([edited, original, orig[edited.columns.drop("orig_id")]]).to_parquet(
        "data/sets/r_edited.parquet", index=False)

    n = gen[gen.set == "nonweb"]
    nj = jobs[jobs.set == "nonweb"]
    kinds = dict(zip(nj.src_id, nj.kind))
    nonweb = pd.concat([
        mk([hid(s, "nw0") for s in nj.src_id], nj.text, 0, "human", {"kind": nj.kind}),
        mk([hid(s, "nw1") for s in n.src_id], n.gen_text, 1, n.generator, {"kind": [kinds[s] for s in n.src_id]}),
    ])
    nonweb.to_parquet("data/sets/r_nonweb.parquet", index=False)

    short = []
    for L in (300, 700):
        t = test.assign(text=test.text.str[:L])
        short.append(mk([hid(i, L) for i in t.id], t.text, t.label, t.generator, {"cut": [L] * len(t)}))
    pd.concat(short).to_parquet("data/sets/r_short.parquet", index=False)
    for name in ("r_paraphrase", "r_edited", "r_nonweb", "r_short"):
        d = pd.read_parquet(f"data/sets/{name}.parquet")
        print(name, len(d), d.groupby("label").size().to_dict())


if __name__ == "__main__":
    main()
