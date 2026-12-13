"""Фолды public для OOF: StratifiedGroupKFold по домену URL."""
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from textutil import domain_of

p = pd.read_parquet("data/public.parquet")
p["domain"] = p.url.map(domain_of)
p["fold"] = -1
for k, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(p, p.label, p.domain)):
    p.loc[p.index[te], "fold"] = k
p[["id", "fold", "domain"]].to_parquet("data/public_folds.parquet", index=False)
print(p.groupby(["fold", "label"]).size().unstack())
