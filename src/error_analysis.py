"""Разбор ошибок ансамбля по OOF на public: самые уверенные ложные срабатывания и пропуски."""
import json

import pandas as pd

cfg = json.load(open("models/ensemble.json"))
pub = pd.read_parquet("data/public.parquet").merge(pd.read_parquet("runs/m/ensemble/public_scores.parquet"), on="id")
pub["pred"] = (pub.score >= cfg["threshold"]).astype(int)
fp = pub[(pub.label == 0) & (pub.pred == 1)].sort_values("score", ascending=False)
fn = pub[(pub.label == 1) & (pub.pred == 0)].sort_values("score")
lines = [f"# Ошибки ансамбля (OOF на public, порог {cfg['threshold']:.3f})", "",
         f"Ложных срабатываний: {len(fp)} из {int((pub.label == 0).sum())} human; "
         f"пропусков: {len(fn)} из {int(pub.label.sum())} LLM.", "",
         "## Ложные срабатывания по языку и длине", "",
         fp.groupby("lang").size().to_frame("n").to_markdown(), "",
         f"медиана длины FP: {fp.length.median():.0f}, всех human: {pub[pub.label == 0].length.median():.0f}", "",
         "## Пропуски по генератору", "",
         pd.concat([fn.generator.value_counts().rename("пропусков"),
                    pub[pub.label == 1].generator.value_counts().rename("всего")], axis=1).to_markdown(), "",
         f"медиана длины FN: {fn.length.median():.0f}, всех LLM: {pub[pub.label == 1].length.median():.0f}", ""]
for title, df in (("Самые уверенные ложные срабатывания", fp.head(8)), ("Самые уверенные пропуски", fn.head(8))):
    lines += [f"## {title}", ""]
    for _, r in df.iterrows():
        t = r.text[:400].replace("\n", " ⏎ ")
        lines += [f"- `{r.id}` {r.generator}, {r.lang}, {r.length} симв., score {r.score:.2f}: {t}", ""]
open("runs/report/errors.md", "w").write("\n".join(lines))
print("\n".join(lines[:30]))
