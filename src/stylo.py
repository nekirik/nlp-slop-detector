"""Стилометрические признаки текста."""
import re

import numpy as np

STYLO = ["log_len", "n_lines", "md_head", "md_bullet", "md_bold", "md_table", "emdash", "endash", "curly_q",
         "ellipsis", "exclam", "question", "colon", "semicolon", "digits", "upper", "punct", "avg_word",
         "ttr", "avg_sent", "std_sent", "avg_para", "empty_lines", "url_like", "nbsp", "cyr"]

_WORD = re.compile(r"\w+", re.U)
_SENT = re.compile(r"[.!?…]+\s")


def stylo(text):
    t = text[:20000]
    n = max(len(t), 1)
    words = _WORD.findall(t.lower())
    nw = max(len(words), 1)
    sents = [s for s in _SENT.split(t) if s.strip()]
    sl = np.array([len(s.split()) for s in sents]) if sents else np.zeros(1)
    lines = t.split("\n")
    paras = [p for p in t.split("\n\n") if p.strip()]
    return [
        np.log1p(len(text)), len(lines) / n * 1000,
        sum(l.lstrip().startswith("#") for l in lines) / max(len(lines), 1),
        sum(bool(re.match(r"\s*([*\-•]|\d+\.)\s", l)) for l in lines) / max(len(lines), 1),
        t.count("**") / n * 1000, t.count("|") / n * 1000,
        t.count("—") / n * 1000, t.count("–") / n * 1000,
        sum(t.count(c) for c in "“”«»’") / n * 1000, (t.count("...") + t.count("…")) / n * 1000,
        t.count("!") / n * 1000, t.count("?") / n * 1000, t.count(":") / n * 1000, t.count(";") / n * 1000,
        sum(c.isdigit() for c in t) / n, sum(c.isupper() for c in t) / n,
        sum((not c.isalnum()) and (not c.isspace()) for c in t) / n,
        np.mean([len(w) for w in words]) if words else 0, len(set(words[:500])) / max(min(nw, 500), 1),
        sl.mean(), sl.std(), np.mean([len(p) for p in paras]) if paras else 0,
        sum(not l.strip() for l in lines) / max(len(lines), 1),
        len(re.findall(r"https?://|www\.", t)) / n * 1000, t.count("\xa0") / n * 1000,
        len(re.findall(r"[а-яё]", t.lower())) / n,
    ]


def stylo_matrix(texts):
    return np.array([stylo(t) for t in texts], dtype=np.float32)
