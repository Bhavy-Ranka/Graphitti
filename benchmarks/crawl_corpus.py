"""Crawl the fixed benchmark corpus once and cache it to benchmarks/.cache/pages.json.

Each URL is crawled at depth 0 with the project's own crawler. Per-page crawl
times are recorded so the ingest benchmark can report crawl cost.

    python benchmarks/crawl_corpus.py
"""
import argparse
import json
import sys
import time
from pathlib import Path

CORPUS_URLS = [
    "https://en.wikipedia.org/wiki/Apple_Inc.",
    "https://en.wikipedia.org/wiki/Microsoft",
    "https://en.wikipedia.org/wiki/Nvidia",
    "https://en.wikipedia.org/wiki/SpaceX",
    "https://en.wikipedia.org/wiki/Tesla,_Inc.",
]
HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-root", default=str(HERE.parent), help="checkout whose crawler to use")
    ap.add_argument("--cache-dir", default=str(HERE / ".cache"))
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.code_root).resolve()))
    from graphitti.crawling.crawler import crawl_sync

    cache = Path(args.cache_dir) / "pages.json"
    pages, timings = [], []
    for url in CORPUS_URLS:
        t0 = time.perf_counter()
        got = crawl_sync(url, max_depth=0, max_pages=1)
        dt = time.perf_counter() - t0
        if got:
            pages.extend(got)
            timings.append({"url": url, "seconds": round(dt, 2), "words": len(got[0]["text"].split())})
            print(f"{url}: {dt:.1f}s, {timings[-1]['words']} words")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"pages": pages, "crawl_timings": timings}, ensure_ascii=False), encoding="utf-8")
    print(f"cached {len(pages)} pages -> {cache}")


if __name__ == "__main__":
    main()
