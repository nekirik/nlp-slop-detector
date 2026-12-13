"""Срез Common Crawl: случайные WARC-файлы краула, HTML -> markdown, язык, домен."""
import argparse
import gzip
import random

import pandas as pd
import requests
from warcio.archiveiterator import ArchiveIterator

from textutil import domain_of, html_to_markdown, lang_of, lid_of

BASE = "https://data.commoncrawl.org/"


def warc_paths(crawl):
    r = requests.get(f"{BASE}crawl-data/{crawl}/warc.paths.gz", timeout=60)
    r.raise_for_status()
    return gzip.decompress(r.content).decode().split()


def iter_pages(path, max_records):
    with requests.get(BASE + path, stream=True, timeout=120) as r:
        r.raise_for_status()
        n = 0
        for rec in ArchiveIterator(r.raw):
            if rec.rec_type != "response":
                continue
            ctype = rec.http_headers.get_header("Content-Type") or ""
            if "html" not in ctype:
                continue
            n += 1
            if n > max_records:
                break
            url = rec.rec_headers.get_header("WARC-Target-URI")
            date = rec.rec_headers.get_header("WARC-Date")
            raw = rec.content_stream().read()
            yield url, date, raw


def decode(raw):
    for enc in ("utf-8", "cp1251", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crawl", required=True)
    ap.add_argument("--n_files", type=int, default=2)
    ap.add_argument("--max_records", type=int, default=25000)
    ap.add_argument("--min_chars", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    paths = warc_paths(a.crawl)
    random.Random(f"{a.crawl}-{a.seed}").shuffle(paths)
    rows = []
    for path in paths[: a.n_files]:
        for url, date, raw in iter_pages(path, a.max_records):
            text = html_to_markdown(decode(raw))
            if len(text) < a.min_chars:
                continue
            rows.append({"crawl": a.crawl, "year": int(a.crawl.split("-")[2]), "date": date, "url": url,
                         "domain": domain_of(url), "lang": lang_of(text), "lid": lid_of(text), "length": len(text), "text": text,
                         "warc": path})
        print(a.crawl, path.rsplit("/", 1)[-1], len(rows), flush=True)
        df = pd.DataFrame(rows).drop_duplicates("text")
        df.to_parquet(a.out, index=False)
    print(a.crawl, "saved", len(df), df.lang.value_counts().to_dict())


if __name__ == "__main__":
    main()
