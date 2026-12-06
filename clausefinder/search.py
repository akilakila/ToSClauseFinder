"""ClauseFinder prototype: find the passages in one policy that match a clause category or a free-text question.

Examples:
  python -m clausefinder.search policy.html --category arbitration
  python -m clausefinder.search policy.txt --query "can they sell my data?" --method embedding -k 3
  python -m clausefinder.search --url https://example.com/terms --category auto_renewal --method all
"""
import argparse
import sys
import textwrap
import pandas as pd

from .config import RAW, CATEGORIES, EMBED_MODEL
from .metrics import rank
from .retrievers import BM25Retriever, EmbeddingRetriever, RegexRetriever
from .segment import segment


def load_text(path, url):
    if url:
        import urllib.request
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 ClauseFinder"})
        return urllib.request.urlopen(req, timeout=30).read().decode("utf-8", errors="replace")
    if path == "-":
        return sys.stdin.read()
    return open(path, encoding="utf-8", errors="replace").read()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", nargs="?", default=None, help="HTML or text file ('-' for stdin)")
    ap.add_argument("--url")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--category", choices=list(CATEGORIES))
    g.add_argument("--query")
    ap.add_argument("--method", default="embedding", choices=["bm25", "embedding", "regex", "all"])
    ap.add_argument("-k", type=int, default=5)
    a = ap.parse_args()
    if not a.path and not a.url:
        ap.error("give a file path or --url")

    passages = segment(load_text(a.path, a.url))
    if not passages:
        sys.exit("no text found")

    regex = None
    query = a.query
    if a.category:
        case = pd.read_csv(RAW / "cases.csv").set_index("id").loc[CATEGORIES[a.category]["case_id"]]
        query = CATEGORIES[a.category]["question"]
        regex = case.docbot_regex if isinstance(case.docbot_regex, str) else None

    methods = ["bm25", "embedding", "regex"] if a.method == "all" else [a.method]
    print(f"{len(passages)} passages | query: {query!r}\n")
    for m in methods:
        if m == "regex":
            if not regex:
                print("[regex] no ToS;DR pattern for this category (only available with --category)\n")
                continue
            s = RegexRetriever(passages).score_pattern(regex)
        elif m == "bm25":
            s = BM25Retriever(passages).score(query)
        else:
            s = EmbeddingRetriever(passages, EMBED_MODEL).score(query)
        print(f"=== {m} ===")
        shown = 0
        for i in rank(s)[: a.k]:
            if m == "regex" and s[i] == 0:
                break
            shown += 1
            print(f"#{shown}  passage {i}  score={s[i]:.3f}")
            print(textwrap.indent(textwrap.fill(passages[i][:700], 100), "    "), "\n")
        if not shown:
            print("    (no matches)\n")


if __name__ == "__main__":
    main()
