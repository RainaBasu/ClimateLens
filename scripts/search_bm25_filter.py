"""
BM25 retrieval for ClimateLens with top-10 frequent word filters.

The query and filter words go through the SAME preprocess_text() function Raina
used on the documents (lowercase -> tokenize -> stopwords -> Porter stem), so
query terms match document terms exactly.

Examples:
  python scripts/search_bm25_filter.py "renewable energy projects in India"
  python scripts/search_bm25_filter.py "flood" --topic extreme_weather
  python scripts/search_bm25_filter.py "net zero" --domain aol.co.uk -k 5
  python scripts/search_bm25_filter.py "carbon tax" --from 2026-11-01 --to 2026-11-30 --sort date
  
  python scripts/search_bm25_filter.py "flood" --words water coastal 
  python scripts/search_bm25_filter.py "flood" --filterwords  # add fliter words after "flood" query
  python scripts/search_bm25_filter.py --test        # run the test queries, save CSV

"""
import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from opensearchpy import OpenSearch

from preprocess_text import STEMMER, STOP_WORDS, preprocess_text   # Raina's module, same folder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
INDEX_NAME = "climatelens"

TEST_QUERIES = [
    "renewable energy projects reducing carbon emissions",
    "heatwave and wildfire damage",
    "carbon tax policy",
    "climate adaptation for coastal flooding",
    "drought impact on crops and farmers",
    "electric vehicles and transport emissions",
    "biodiversity loss and ecosystem protection",
    "net zero targets of governments",
]

client = OpenSearch(hosts=[{"host": "localhost", "port": 9200}], use_ssl=False)


def build_query(processed_query, k, topic=None, domain=None,
                date_from=None, date_to=None, sort="relevance",
                filter_words=None):
    filters = []
    if topic:
        filters.append({"term": {"topic": topic}})
    if domain:
        filters.append({"term": {"domain": domain}})
    if date_from or date_to:
        date_range = {}
        if date_from:
            date_range["gte"] = date_from
        if date_to:
            date_range["lte"] = date_to
        filters.append({"range": {"date": date_range}})

    # Intersection (AND) logic: every selected word must appear in processed_text
    for word in filter_words or []:
        for token in preprocess_text(word).split():
            filters.append({"term": {"processed_text": token}})

    body = {
        "size": k,
        "query": {
            "bool": {
                # "must" is scored with BM25
                "must": [{"match": {"processed_text": processed_query}}],
                # "filter" narrows results but does NOT change scores
                "filter": filters,
            }
        },
        "_source": ["title", "desc", "url", "topic", "domain", "outletName", "date"],
    }
    if sort == "date":
        body["sort"] = [{"date": "desc"}, "_score"]
    return body


def search(query, k=10, **kwargs):
    """Return a list of result dicts. Import this from FastAPI / evaluation code."""
    processed_query = preprocess_text(query)
    if not processed_query:
        return []          # query was only stopwords / symbols

    body = build_query(processed_query, k, **kwargs)
    response = client.search(index=INDEX_NAME, body=body)

    results = []
    for rank, hit in enumerate(response["hits"]["hits"], start=1):
        src = hit["_source"]
        results.append({
            "rank": rank,
            "score": hit["_score"],
            "doc_id": hit["_id"],
            "title": src["title"],
            "desc": src.get("desc"),
            "topic": src["topic"],
            "source": src.get("outletName") or src["domain"],
            "date": src["date"],
            "url": src["url"],
        })
    return results


def get_top_words(query, results, n=10):
    """Return top-n frequent non-query words from retrieved titles and descriptions."""
    query_stems = set(preprocess_text(query).split())
    stem_counts = Counter()
    word_forms = defaultdict(Counter)

    for r in results:
        text = f"{r['title'] or ''} {r.get('desc') or ''}".lower()
        text = re.sub(r"http\S+|www\S+", " ", text)
        for token in re.findall(r"[a-z0-9]+", text):
            if token in STOP_WORDS or len(token) <= 1 or token.isdigit():
                continue
            stem = STEMMER.stem(token)
            if stem not in query_stems:
                stem_counts[stem] += 1
                word_forms[stem][token] += 1

    return [
        {"word": word_forms[stem].most_common(1)[0][0], "count": count}
        for stem, count in stem_counts.most_common(n)
    ]


def print_results(query, results, filter_words=None):
    tag = f"  |  filters: {filter_words}" if filter_words else ""
    print(f'\nQuery: "{query}"  ->  processed: "{preprocess_text(query)}"{tag}')
    if not results:
        print("  No results.")
        return
    for r in results:
        score = f"{r['score']:.3f}" if r["score"] is not None else "-"
        print(f"{r['rank']:>2}. [{score}] {r['title']}")
        print(f"      {r['topic']} | {r['source']} | {r['date'][:10]}")
        print(f"      {r['url']}")


def print_top_words(top_words, filter_words=None):
    selected_stems = {preprocess_text(w) for w in (filter_words or [])}
    print("\nTop 10 Frequent Words:")
    for i, item in enumerate(top_words, start=1):
        mark = "x" if preprocess_text(item["word"]) in selected_stems else " "
        print(f"  [{mark}] {i:>2}. {item['word']} ({item['count']})")


def run_test_queries(k):
    RESULTS_DIR.mkdir(exist_ok=True)
    rows = []
    for q in TEST_QUERIES:
        results = search(q, k=k)
        print_results(q, results)
        for r in results:
            rows.append({"query": q, **r})
    out = RESULTS_DIR / "bm25_baseline_results.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nSaved {len(rows)} rows to {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="?", help="search text")
    parser.add_argument("-k", type=int, default=10, help="number of results")
    parser.add_argument("--topic", help="e.g. renewable_energy, extreme_weather")
    parser.add_argument("--domain", help="e.g. reuters.com")
    parser.add_argument("--from", dest="date_from", help="YYYY-MM-DD")
    parser.add_argument("--to", dest="date_to", help="YYYY-MM-DD")
    parser.add_argument("--sort", choices=["relevance", "date"], default="relevance")
    parser.add_argument("--words", nargs="+", default=[], help="intersect words as filters")
    parser.add_argument("-fw", "--filterwords", action="store_true", help="pick from top 10 words")
    parser.add_argument("--test", action="store_true", help="run built-in test queries")
    args = parser.parse_args()

    if args.test:
        run_test_queries(args.k)
    elif args.query:
        selected = list(args.words)
        results = search(args.query, k=args.k, topic=args.topic, domain=args.domain,
                         date_from=args.date_from, date_to=args.date_to, sort=args.sort,
                         filter_words=selected)
        print_results(args.query, results, selected)

        top_words = get_top_words(args.query, results, n=10)
        print_top_words(top_words, selected)

        if args.filterwords and top_words:
            picks = input("\nSelect word numbers to intersect (e.g. 1 3): ").split()
            chosen = [top_words[int(p) - 1]["word"] for p in picks if p.isdigit() and 1 <= int(p) <= len(top_words)]
            if chosen:
                selected = list(dict.fromkeys(selected + chosen))
                results = search(args.query, k=args.k, topic=args.topic, domain=args.domain,
                                 date_from=args.date_from, date_to=args.date_to, sort=args.sort,
                                 filter_words=selected)
                print_results(args.query, results, selected)
                print_top_words(top_words, selected)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()