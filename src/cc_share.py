"""Доля LLM-текста в срезах Common Crawl: наивная доля, поправка (q - FPR) / (TPR - FPR), бутстреп-интервалы."""
import argparse

import numpy as np
import pandas as pd

LANGS = ("en", "ru", "other")


def corrected(q, fpr, tpr):
    return np.clip((q - fpr) / np.maximum(tpr - fpr, 1e-6), 0, 1)


def boot_share(pred, hum, llm, rng, n_boot):
    """Точечная оценка и бутстреп-выборка скорректированной доли."""
    q = pred.mean()
    qb = rng.binomial(len(pred), q, n_boot) / len(pred)
    fb = rng.binomial(len(hum), hum.mean(), n_boot) / len(hum)
    tb = rng.binomial(len(llm), llm.mean(), n_boot) / len(llm)
    return q, float(corrected(q, hum.mean(), llm.mean())), corrected(qb, fb, tb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default="data/sets/share_sample.parquet")
    ap.add_argument("--population", default="data/share_docs.parquet")
    ap.add_argument("--scores", required=True)
    ap.add_argument("--calib", nargs="+", required=True, help="parquet id, label, lang + scores в --calib_scores")
    ap.add_argument("--calib_scores", nargs="+", required=True)
    ap.add_argument("--threshold", type=float, required=True)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--top_domains", type=int, default=15)
    ap.add_argument("--topics", default="", help="parquet id, topic")
    ap.add_argument("--out", default="cc_share.csv")
    a = ap.parse_args()

    docs = pd.read_parquet(a.docs, columns=["id", "domain", "year", "lid"]).merge(pd.read_parquet(a.scores), on="id")
    docs["pred"] = (docs.score >= a.threshold).astype(int)
    docs["lang"] = np.where(docs.lid.isin(["en", "ru"]), docs.lid, "other")
    docs["zone"] = "*." + docs.domain.str.rsplit(".", n=1).str[-1]
    pop = pd.read_parquet(a.population, columns=["year", "lid"])
    pop["lang"] = np.where(pop.lid.isin(["en", "ru"]), pop.lid, "other")
    weights = pop.groupby(["year", "lang"]).size().unstack(fill_value=0)
    weights = weights.div(weights.sum(1), axis=0)

    cal = pd.concat([pd.read_parquet(p)[["id", "label", "lang"]].merge(pd.read_parquet(s), on="id")
                     for p, s in zip(a.calib, a.calib_scores)], ignore_index=True)
    cal["pred"] = (cal.score >= a.threshold).astype(int)
    rng = np.random.default_rng(0)

    def calib_for(lang):
        c = cal if lang == "other" else cal[cal.lang == lang]
        return c[c.label == 0].pred.values, c[c.label == 1].pred.values

    calib_rates = {l: {"fpr": float(calib_for(l)[0].mean()), "tpr": float(calib_for(l)[1].mean()),
                       "n_h": len(calib_for(l)[0]), "n_m": len(calib_for(l)[1])} for l in LANGS}
    print("calibration", calib_rates)

    rows = []

    def add(year, lang, domain, sub, l_cal):
        if len(sub) < 20:
            return None
        h, m = calib_for(l_cal)
        q, p, b = boot_share(sub.pred.values, h, m, rng, a.n_boot)
        rows.append({"year": year, "lang": lang, "domain": domain, "n_docs": len(sub), "raw_share": q,
                     "corrected_share": p, "ci_low": np.percentile(b, 2.5), "ci_high": np.percentile(b, 97.5)})
        return q, p, b

    for y in sorted(docs.year.unique()):
        parts = {}
        for l in LANGS:
            r = add(int(y), l, "*", docs[(docs.year == y) & (docs.lang == l)], l)
            if r is not None:
                parts[l] = r
        w = weights.loc[y]
        q = sum(w[l] * parts[l][0] for l in parts)
        p = sum(w[l] * parts[l][1] for l in parts)
        b = sum(w[l] * parts[l][2] for l in parts)
        rows.append({"year": int(y), "lang": "all", "domain": "*", "n_docs": int((docs.year == y).sum()),
                     "raw_share": q, "corrected_share": p, "ci_low": np.percentile(b, 2.5),
                     "ci_high": np.percentile(b, 97.5)})
    periods = {"2018-2021": docs.year <= 2021, "2023-2026": docs.year >= 2023}
    for per, mask in periods.items():
        for l in ("en", "ru"):
            sub = docs[mask & (docs.lang == l)]
            for z in sub.zone.value_counts().head(8).index:
                add(per, l, z, sub[sub.zone == z], l)
            for dom in sub.domain.value_counts().head(a.top_domains).index:
                add(per, l, dom, sub[sub.domain == dom], l)
    if a.topics:
        docs = docs.merge(pd.read_parquet(a.topics), on="id", how="left")
        for per, mask in {"2018-2021": docs.year <= 2021, "2023-2026": docs.year >= 2023}.items():
            for l in ("en", "ru"):
                sub = docs[mask & (docs.lang == l)]
                for t in sorted(sub.topic.dropna().unique()):
                    add(per, l, f"topic:{t}", sub[sub.topic == t], l)
    out = pd.DataFrame(rows).round(4)
    out.to_csv(a.out, index=False)
    with pd.option_context("display.width", 200):
        print(out[out.domain == "*"].to_string(index=False))


if __name__ == "__main__":
    main()
