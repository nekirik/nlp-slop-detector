"""Задания для проверки устойчивости: перефразирование LLM-текста, правка human-текста LLM, не-веб тексты."""
import argparse
import glob
import hashlib
import re

import pandas as pd

from assemble import split_of

PARA = {"default": "Llama-3.1-8B-Instruct", "Llama-3.1-8B-Instruct": "Qwen2.5-7B-Instruct"}
FORUM = re.compile(r"forum|stackexchange|stackoverflow|otvet|answers|reddit|quora|board|thread|cyberforum|4pda|"
                   r"toster|qna|question|vopros", re.I)
SCI = re.compile(r"arxiv|ncbi|pubmed|researchgate|sciencedirect|springer|wiley|cyberleninka|elibrary|nature\.com|"
                 r"plos|mdpi|frontiersin|jstor|semanticscholar|\.edu$|\.ac\.", re.I)
CODE = re.compile(r"```|\bdef \w+\(|\bfunction \w*\(|#include|\bpublic static\b|\bSELECT .* FROM\b|=>|\};", re.S)


def kind_of(domain, url, text):
    if CODE.search(text[:5000]):
        return "code"
    if SCI.search(domain):
        return "science"
    if FORUM.search(domain) or FORUM.search(url):
        return "forum"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_glob", default="data/gen/*.parquet")
    ap.add_argument("--jobs", default="data/jobs.parquet")
    ap.add_argument("--cc_glob", default="data/cc/share_CC-MAIN-20[12][0189]-*.parquet")
    ap.add_argument("--n", type=int, default=700)
    ap.add_argument("--out", default="data/robust_jobs.parquet")
    a = ap.parse_args()

    jobs = pd.read_parquet(a.jobs)
    jobs = jobs[jobs.domain.map(split_of) == "test"]
    gen = pd.concat([pd.read_parquet(p) for p in glob.glob(a.gen_glob)])
    gen = gen[(gen.domain.map(split_of) == "test") & (gen.gen_text.str.len() > 200)]
    gen = gen[gen.prompt_lang.isin(["en", "ru"])].sample(min(a.n, len(gen)), random_state=0)
    para = pd.DataFrame({"src_id": gen.src_id + "_h", "text": gen.gen_text, "lang": gen.prompt_lang,
                         "task": "humanize", "orig_generator": gen.generator, "domain": gen.domain, "year": gen.year,
                         "generator": gen.generator.map(lambda g: PARA.get(g, PARA["default"])), "set": "paraphrase"})
    hum = jobs.sample(min(a.n, len(jobs)), random_state=1)
    edit = pd.DataFrame({"src_id": hum.src_id + "_e", "text": hum.text, "lang": hum.lang, "task": "edit",
                         "orig_generator": "human", "domain": hum.domain, "year": hum.year,
                         "generator": ["Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct"] * (len(hum) // 2) +
                                      ["Qwen2.5-7B-Instruct"] * (len(hum) % 2), "set": "edited_human"})
    cc = pd.concat([pd.read_parquet(p) for p in glob.glob(a.cc_glob)])
    cc = cc[(cc.year <= 2021) & cc.lid.isin(["en", "ru"]) & (cc.lid == cc.lang) & cc.length.between(300, 30000)]
    cc["kind"] = [kind_of(d, u, t) for d, u, t in zip(cc.domain, cc.url, cc.text)]
    cc = cc.dropna(subset=["kind"]).groupby("kind", group_keys=False).apply(
        lambda g: g.sample(min(len(g), 300), random_state=2))
    nonweb = pd.DataFrame({"src_id": [hashlib.md5(u.encode()).hexdigest()[:16] + "_n" for u in cc.url],
                           "text": cc.text, "lang": cc.lang, "task": "rewrite", "orig_generator": "human",
                           "domain": cc.domain, "year": cc.year, "kind": cc.kind, "set": "nonweb",
                           "generator": ["Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct", "gemma-2-9b-it"] * (len(cc) // 3)
                                        + ["Qwen2.5-7B-Instruct"] * (len(cc) % 3)})
    out = pd.concat([para, edit, nonweb], ignore_index=True)
    out.to_parquet(a.out, index=False)
    print(out.groupby(["set", "generator"]).size(), nonweb.kind.value_counts())


if __name__ == "__main__":
    main()
