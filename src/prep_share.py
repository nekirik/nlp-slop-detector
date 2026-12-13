"""Документы срезов CC для оценки доли: дедупликация, id, язык."""
import glob
import hashlib

import pandas as pd

docs = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob("data/cc/share_*.parquet"))], ignore_index=True)
docs = docs[docs.length >= 200].drop_duplicates("text").drop_duplicates("url")
docs["id"] = [hashlib.md5(u.encode()).hexdigest()[:16] for u in docs.url]
docs[["id", "url", "domain", "year", "crawl", "lang", "lid", "length", "text"]].to_parquet("data/share_docs.parquet",
                                                                                         index=False)
print(len(docs), docs.groupby("year").size().to_dict())
