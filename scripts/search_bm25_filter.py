"""
BM25 and Modified RM3 Relevance Feedback retrieval for ClimateLens.

Backward-compatible with the baseline CLI and imports (search, build_query,
get_top_words, preprocess_text, STEMMER, STOP_WORDS, TEST_QUERIES), while adding
the Two-Stage Modified RM3 Relevance Feedback Model:

  Stage 1: Okapi BM25 candidate retrieval (+ hard metadata filters M)
  Stage 2: Modified RM3 query language model interpolation over:
             - Original query Q_0                -> P(w | theta_Q)
             - Top-M BM25 PRF documents F_BM25   -> P_1(w | F_BM25)  [Dirichlet RM1]
             - Clicked / relevant docs F_click   -> P_1(w | F_click) [Dirichlet RM1]
             - Explicit FILTER BY terms T_exp    -> P(w | theta_exp) [IDF-weighted]
             - LLM suggested words L             -> P(w | theta_L)   [Rank-decay + phrase boost]
           followed by Weighted BM25 execution in OpenSearch (bool.should boosts + hard filters M).

Examples:
  python scripts/search_bm25_filter.py "renewable energy projects in India"
  python scripts/search_bm25_filter.py "flood" --topic extreme_weather
  python scripts/search_bm25_filter.py "net zero" --domain aol.co.uk -k 5
  python scripts/search_bm25_filter.py "carbon tax" --from 2026-11-01 --to 2026-11-30 --sort date
  python scripts/search_bm25_filter.py "flood" --rm3
  python scripts/search_bm25_filter.py --test
"""
from __future__ import annotations

import argparse
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from opensearchpy import OpenSearch

from preprocess_text import STEMMER, STOP_WORDS, preprocess_text  # Raina's module, same folder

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

# Default hyperparameters for the Modified RM3 Relevance Feedback Model
DEFAULT_RM3_CONFIG: dict[str, float | int] = {
    "w_query": 0.45,            # Original query Q_0 anchor weight
    "w_prf": 0.15,              # Top-M BM25 pseudo-relevance feedback weight
    "w_click": 0.25,            # Implicit clicks / explicit relevant docs weight
    "w_exp": 0.15,              # Explicit FILTER BY terms (Soft RM3 mode) weight
    "w_llm": 0.15,              # LLM-suggested query words weight
    "prf_docs": 15,             # Top-M documents used for PRF RM1 estimation
    "expansion_terms": 20,      # Maximum retained terms m in final theta'_Q
    "dirichlet_mu": 1000.0,     # Dirichlet prior smoothing parameter mu
    "min_token_len": 3,         # Minimum stem length for non-query expansion terms
    "boost_scale": 10.0,        # Multiplier mapping normalized weights to OpenSearch boosts
    "phrase_boost_factor": 0.5, # Relative boost factor for multi-word LLM match_phrase clauses
}

client = OpenSearch(hosts=[{"host": "localhost", "port": 9200}], use_ssl=False)

_SOURCE_FIELDS = [
    "title",
    "desc",
    "processed_text",
    "url",
    "topic",
    "domain",
    "outletName",
    "date",
]


def _build_hard_filters(
    topic=None,
    domain=None,
    date_from=None,
    date_to=None,
    hard_filter_words=None,
) -> list[dict]:
    """Build OpenSearch bool.filter clauses for hard metadata & optional AND words."""
    filters: list[dict] = []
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

    for word in hard_filter_words or []:
        for token in preprocess_text(str(word)).split():
            filters.append({"term": {"processed_text": token}})

    return filters


def build_query(
    processed_query,
    k,
    topic=None,
    domain=None,
    date_from=None,
    date_to=None,
    sort="relevance",
    filter_words=None,
):
    """Build baseline Okapi BM25 OpenSearch DSL query."""
    filters = _build_hard_filters(
        topic=topic,
        domain=domain,
        date_from=date_from,
        date_to=date_to,
        hard_filter_words=filter_words,
    )

    body = {
        "size": k,
        "query": {
            "bool": {
                # "must" is scored with BM25
                "must": [{"match": {"processed_text": processed_query}}],
                # "filter" narrows results without altering BM25 scores
                "filter": filters,
            }
        },
        "_source": _SOURCE_FIELDS,
    }
    if sort == "date":
        body["sort"] = [{"date": "desc"}, "_score"]
    return body


def _parse_hits(response: dict) -> list[dict]:
    """Convert OpenSearch hit payload into ClimateAction result dicts."""
    results = []
    for rank, hit in enumerate(response.get("hits", {}).get("hits", []), start=1):
        src = hit.get("_source", {})
        results.append({
            "rank": rank,
            "score": hit.get("_score"),
            "doc_id": hit.get("_id"),
            "title": src.get("title", ""),
            "desc": src.get("desc"),
            "processed_text": src.get("processed_text"),
            "topic": src.get("topic", ""),
            "source": src.get("outletName") or src.get("domain", ""),
            "date": src.get("date", ""),
            "url": src.get("url", ""),
        })
    return results


def search(query, k=10, **kwargs):
    """Run Stage-1 Baseline BM25 search and return a list of result dicts."""
    processed_query = preprocess_text(query)
    if not processed_query:
        return []  # query was only stopwords / symbols

    body = build_query(processed_query, k, **kwargs)
    response = client.search(index=INDEX_NAME, body=body)
    return _parse_hits(response)


# ==============================================================================
# Modified RM3 Relevance Feedback Model Helpers
# ==============================================================================

def _get_doc_tokens(doc: dict) -> list[str]:
    """Extract preprocessed stems from a document dict (prefers indexed processed_text)."""
    processed = doc.get("processed_text")
    if isinstance(processed, str) and processed.strip():
        return processed.split()
    fallback_text = f"{doc.get('title') or ''} {doc.get('desc') or ''}"
    return preprocess_text(fallback_text).split()


def build_surface_form_map(
    docs: list[dict],
    extra_phrases: list[str] | None = None,
) -> dict[str, str]:
    """Map Porter stems back to readable surface forms for UI display."""
    word_forms: dict[str, Counter] = defaultdict(Counter)

    for doc in docs or []:
        text = f"{doc.get('title') or ''} {doc.get('desc') or ''}".lower()
        text = re.sub(r"http\S+|www\S+", " ", text)
        for token in re.findall(r"[a-z0-9]+", text):
            if token in STOP_WORDS or len(token) <= 1 or token.isdigit():
                continue
            stem = STEMMER.stem(token)
            word_forms[stem][token] += 1

    # Give user query / filter / LLM words priority as clean readable forms
    for phrase in extra_phrases or []:
        for token in re.findall(r"[a-z0-9]+", str(phrase).lower()):
            if token in STOP_WORDS or len(token) <= 1 or token.isdigit():
                continue
            stem = STEMMER.stem(token)
            word_forms[stem][token] += 5

    return {
        stem: counter.most_common(1)[0][0]
        for stem, counter in word_forms.items()
        if counter
    }


def _compute_background_model(docs: list[dict]) -> dict[str, float]:
    """Estimate background collection language model P(w | C) over available candidate docs."""
    cf: Counter = Counter()
    total_tokens = 0
    for doc in docs:
        tokens = _get_doc_tokens(doc)
        cf.update(tokens)
        total_tokens += len(tokens)
    if total_tokens == 0:
        return {}
    return {w: count / total_tokens for w, count in cf.items()}


def estimate_rm1(
    query_stems: list[str],
    feedback_docs: list[dict],
    doc_priors: list[float],
    bg_probs: dict[str, float],
    mu: float = 1000.0,
    min_token_len: int = 3,
    query_stem_set: set[str] | None = None,
) -> dict[str, float]:
    """
    Estimate Dirichlet-smoothed RM1 relevance model:
        P(w | theta_D) = (c(w, D) + mu * P(w | C)) / (|D| + mu)
        P_1(w | F) proportional to sum_{D in F} P(w | theta_D) * P(theta_D) * prod_{q in Q} P(q | theta_D)
    Uses log-space query likelihood with log-sum-exp stabilization.
    """
    if not feedback_docs or not query_stems:
        return {}

    query_stem_set = query_stem_set or set(query_stems)
    eps = 1e-12
    default_bg = 1.0 / max(len(bg_probs), 1000)

    doc_counters: list[tuple[Counter, int]] = []
    log_weights: list[float] = []

    for doc, prior in zip(feedback_docs, doc_priors):
        tokens = _get_doc_tokens(doc)
        doc_len = len(tokens)
        if doc_len == 0:
            continue
        tf = Counter(tokens)
        doc_counters.append((tf, doc_len))

        denom = doc_len + mu
        log_q_lik = 0.0
        for q in query_stems:
            p_bg = bg_probs.get(q, default_bg)
            p_q_d = (tf.get(q, 0) + mu * p_bg) / denom
            log_q_lik += math.log(max(p_q_d, eps))

        log_weights.append(math.log(max(prior, eps)) + log_q_lik)

    if not doc_counters:
        return {}

    # Stabilized posterior document weights P(theta_D | Q)
    max_lw = max(log_weights)
    exp_weights = [math.exp(lw - max_lw) for lw in log_weights]
    sum_exp = sum(exp_weights) or 1.0
    posteriors = [ew / sum_exp for ew in exp_weights]

    # Accumulate P_1(w | F) over vocabulary present in the feedback documents
    rm1_scores: dict[str, float] = defaultdict(float)
    for (tf, doc_len), post in zip(doc_counters, posteriors):
        denom = doc_len + mu
        for w, count in tf.items():
            if w.isdigit():
                continue
            if w not in query_stem_set and len(w) < min_token_len:
                continue
            p_bg = bg_probs.get(w, default_bg)
            p_w_d = (count + mu * p_bg) / denom
            rm1_scores[w] += post * p_w_d

    total = sum(rm1_scores.values())
    if total <= 0:
        return {}
    return {w: score / total for w, score in rm1_scores.items()}


def estimate_prf_distribution(
    query_stems: list[str],
    candidate_docs: list[dict],
    bg_probs: dict[str, float],
    prf_docs: int = 15,
    mu: float = 1000.0,
    min_token_len: int = 3,
) -> tuple[dict[str, float], int]:
    """Estimate P_PRF(w) from top-M Stage-1 BM25 documents with sum-normalized BM25 priors."""
    top_docs = list(candidate_docs[: max(1, int(prf_docs))]) if candidate_docs else []
    if not top_docs:
        return {}, 0

    raw_scores = [max(float(d.get("score") or 0.0), 1e-6) for d in top_docs]
    score_sum = sum(raw_scores) or float(len(top_docs))
    priors = [s / score_sum for s in raw_scores]

    dist = estimate_rm1(
        query_stems=query_stems,
        feedback_docs=top_docs,
        doc_priors=priors,
        bg_probs=bg_probs,
        mu=mu,
        min_token_len=min_token_len,
    )
    return dist, len(top_docs)


def estimate_click_distribution(
    query_stems: list[str],
    clicked_docs: list[dict],
    bg_probs: dict[str, float],
    mu: float = 1000.0,
    min_token_len: int = 3,
) -> tuple[dict[str, float], int]:
    """
    Estimate P_click(w) from clicked / marked-relevant documents.
    Uses click-count + position-bias prior: (1 + log(n_click)) / log2(1 + rank).
    """
    if not clicked_docs:
        return {}, 0

    raw_priors = []
    for doc in clicked_docs:
        n_click = max(1, int(doc.get("click_count", 1)))
        rank = max(1, int(doc.get("rank", 1)))
        prior = (1.0 + math.log(n_click)) / math.log2(1.0 + rank)
        raw_priors.append(max(prior, 1e-6))

    prior_sum = sum(raw_priors) or float(len(clicked_docs))
    priors = [p / prior_sum for p in raw_priors]

    dist = estimate_rm1(
        query_stems=query_stems,
        feedback_docs=clicked_docs,
        doc_priors=priors,
        bg_probs=bg_probs,
        mu=mu,
        min_token_len=min_token_len,
    )
    return dist, len(clicked_docs)


def estimate_explicit_term_distribution(
    exp_filter_words: list[str],
    candidate_docs: list[dict],
) -> dict[str, float]:
    """Estimate IDF-weighted P(w | theta_exp) for explicitly checked FILTER BY terms."""
    if not exp_filter_words:
        return {}

    stems: list[str] = []
    for word in exp_filter_words:
        for stem in preprocess_text(str(word)).split():
            if stem not in stems:
                stems.append(stem)

    if not stems:
        return {}

    # Compute local BM25-style IDF over candidate pool (fallback to uniform if no docs)
    n_docs = len(candidate_docs)
    if n_docs == 0:
        uniform = 1.0 / len(stems)
        return {s: uniform for s in stems}

    df_counts = Counter()
    for doc in candidate_docs:
        unique_tokens = set(_get_doc_tokens(doc))
        for s in stems:
            if s in unique_tokens:
                df_counts[s] += 1

    idf_weights = {}
    for s in stems:
        df = df_counts.get(s, 0)
        idf = math.log(((n_docs - df + 0.5) / (df + 0.5)) + 1.0)
        idf_weights[s] = max(idf, 0.1)

    total = sum(idf_weights.values()) or 1.0
    return {s: w / total for s, w in idf_weights.items()}


def estimate_llm_distribution(
    llm_words: list[str],
) -> tuple[dict[str, float], dict[str, float]]:
    """
    Estimate P(w | theta_L) from ranked LLM-suggested terms using mild rank decay
    1 / log2(rank + 1). Multi-word phrases distribute their weight across stemmed
    unigrams AND are returned separately for auxiliary OpenSearch match_phrase boosting.
    """
    if not llm_words:
        return {}, {}

    unigram_weights: dict[str, float] = defaultdict(float)
    phrase_weights: dict[str, float] = {}

    for rank, raw_term in enumerate(llm_words, start=1):
        cleaned = " ".join(str(raw_term).strip().split())
        if not cleaned:
            continue
        decay_weight = 1.0 / math.log2(rank + 1.0)
        stems = preprocess_text(cleaned).split()
        if not stems:
            continue

        per_stem_weight = decay_weight / len(stems)
        for stem in stems:
            unigram_weights[stem] += per_stem_weight

        if len(cleaned.split()) >= 2:
            phrase_weights[cleaned] = phrase_weights.get(cleaned, 0.0) + decay_weight

    uni_total = sum(unigram_weights.values())
    if uni_total > 0:
        unigram_dist = {w: val / uni_total for w, val in unigram_weights.items()}
    else:
        unigram_dist = {}

    phrase_total = sum(phrase_weights.values())
    if phrase_total > 0:
        phrase_dist = {p: val / phrase_total for p, val in phrase_weights.items()}
    else:
        phrase_dist = {}

    return unigram_dist, phrase_dist


def compute_modified_rm3(
    base_query: str,
    candidate_docs: list[dict],
    clicked_docs: list[dict] | None = None,
    exp_filter_words: list[str] | None = None,
    llm_words: list[str] | None = None,
    excluded_stems: list[str] | set[str] | None = None,
    rm3_config: dict | None = None,
    use_prf: bool = True,
) -> dict:
    """
    Compute the Modified RM3 interpolated query model theta'_Q:
        P(w | theta'_Q) = w_Q * P(w | Q)
                        + w_PRF * P_PRF(w)
                        + w_click * P_click(w)
                        + w_exp * P(w | theta_exp)
                        + w_LLM * P(w | theta_L)
    Active signal weights are proportionally re-normalized to sum to 1.0 whenever
    one or more feedback channels are empty.
    """
    cfg = {**DEFAULT_RM3_CONFIG, **(rm3_config or {})}
    query_stems = preprocess_text(base_query).split()
    if not query_stems:
        return {
            "term_weights": {},
            "phrase_weights": {},
            "active_weights": {"query": 0.0, "prf": 0.0, "click": 0.0, "exp": 0.0, "llm": 0.0},
            "terms_detail": [],
            "prf_count": 0,
            "click_count": 0,
            "exp_count": 0,
            "llm_count": 0,
        }

    # 1. Original Query MLE: P(w | theta_Q)
    q_counts = Counter(query_stems)
    q_len = len(query_stems)
    p_query = {w: c / q_len for w, c in q_counts.items()}
    query_stem_set = set(p_query.keys())

    # Background model for Dirichlet smoothing
    all_docs_for_bg = list(candidate_docs or [])
    seen_ids = {d.get("doc_id") for d in all_docs_for_bg if d.get("doc_id")}
    for cdoc in clicked_docs or []:
        cid = cdoc.get("doc_id")
        if not cid or cid not in seen_ids:
            all_docs_for_bg.append(cdoc)
            if cid:
                seen_ids.add(cid)
    bg_probs = _compute_background_model(all_docs_for_bg)

    mu = float(cfg["dirichlet_mu"])
    min_len = int(cfg["min_token_len"])

    # 2. Top-M PRF RM1 distribution
    if use_prf and candidate_docs and float(cfg["w_prf"]) > 0:
        p_prf, prf_count = estimate_prf_distribution(
            query_stems=query_stems,
            candidate_docs=candidate_docs,
            bg_probs=bg_probs,
            prf_docs=int(cfg["prf_docs"]),
            mu=mu,
            min_token_len=min_len,
        )
    else:
        p_prf, prf_count = {}, 0

    # 3. Implicit Click / Relevant Docs RM1 distribution
    if clicked_docs and float(cfg["w_click"]) > 0:
        p_click, click_count = estimate_click_distribution(
            query_stems=query_stems,
            clicked_docs=clicked_docs,
            bg_probs=bg_probs,
            mu=mu,
            min_token_len=min_len,
        )
    else:
        p_click, click_count = {}, 0

    # 4. Explicit FILTER BY term distribution (Soft RM3 mode)
    if exp_filter_words and float(cfg["w_exp"]) > 0:
        p_exp = estimate_explicit_term_distribution(exp_filter_words, candidate_docs or [])
        exp_count = len(exp_filter_words)
    else:
        p_exp = {}
        exp_count = 0

    # 5. LLM-suggested words distribution (+ multi-word phrases)
    if llm_words and float(cfg["w_llm"]) > 0:
        p_llm, raw_phrase_dist = estimate_llm_distribution(llm_words)
        llm_count = len(llm_words)
    else:
        p_llm, raw_phrase_dist = {}, {}
        llm_count = 0

    # Proportional re-normalization of active channel weights
    raw_active = {
        "query": max(0.0, float(cfg["w_query"])) if p_query else 0.0,
        "prf": max(0.0, float(cfg["w_prf"])) if p_prf else 0.0,
        "click": max(0.0, float(cfg["w_click"])) if p_click else 0.0,
        "exp": max(0.0, float(cfg["w_exp"])) if p_exp else 0.0,
        "llm": max(0.0, float(cfg["w_llm"])) if p_llm else 0.0,
    }
    w_sum = sum(raw_active.values())
    if w_sum <= 0:
        active_weights = {"query": 1.0, "prf": 0.0, "click": 0.0, "exp": 0.0, "llm": 0.0}
    else:
        active_weights = {k: v / w_sum for k, v in raw_active.items()}

    # Interpolate P(w | theta'_Q) and track source attribution
    excluded = {str(s).strip().lower() for s in (excluded_stems or [])} - query_stem_set
    vocab = set(p_query) | set(p_prf) | set(p_click) | set(p_exp) | set(p_llm)

    combined: dict[str, float] = {}
    sources_map: dict[str, list[str]] = {}

    for w in vocab:
        if w in excluded:
            continue
        score = (
            active_weights["query"] * p_query.get(w, 0.0)
            + active_weights["prf"] * p_prf.get(w, 0.0)
            + active_weights["click"] * p_click.get(w, 0.0)
            + active_weights["exp"] * p_exp.get(w, 0.0)
            + active_weights["llm"] * p_llm.get(w, 0.0)
        )
        if score <= 0:
            continue
        combined[w] = score

        srcs = []
        if w in p_query:
            srcs.append("Query")
        if w in p_click and active_weights["click"] > 0:
            srcs.append("Click")
        if w in p_exp and active_weights["exp"] > 0:
            srcs.append("Filter")
        if w in p_llm and active_weights["llm"] > 0:
            srcs.append("LLM")
        if w in p_prf and active_weights["prf"] > 0:
            srcs.append("PRF")
        sources_map[w] = srcs

    # Truncate to top-m terms while ALWAYS preserving all original query stems
    max_terms = max(len(query_stem_set), int(cfg["expansion_terms"]))
    sorted_terms = sorted(combined.items(), key=lambda kv: (-kv[1], kv[0]))

    kept: dict[str, float] = {}
    for q_stem in query_stem_set:
        if q_stem in combined:
            kept[q_stem] = combined[q_stem]
    for w, val in sorted_terms:
        if len(kept) >= max_terms:
            break
        if w not in kept:
            kept[w] = val

    # Renormalize truncated distribution so sum(lambda_w) == 1.0
    kept_sum = sum(kept.values()) or 1.0
    term_weights = {
        w: round(val / kept_sum, 6)
        for w, val in sorted(kept.items(), key=lambda kv: (-kv[1], kv[0]))
    }

    # Scale auxiliary multi-word LLM phrase weights by active LLM channel weight
    phrase_weights = {
        phrase: round(active_weights["llm"] * val, 6)
        for phrase, val in raw_phrase_dist.items()
        if active_weights["llm"] > 0
    }

    # Build readable display names for UI transparency
    extra_phrases = [base_query] + list(exp_filter_words or []) + list(llm_words or [])
    surface_map = build_surface_form_map(all_docs_for_bg, extra_phrases=extra_phrases)

    terms_detail = [
        {
            "stem": stem,
            "display": surface_map.get(stem, stem),
            "weight": weight,
            "sources": sources_map.get(stem, []),
            "is_query": stem in query_stem_set,
        }
        for stem, weight in term_weights.items()
    ]

    return {
        "term_weights": term_weights,
        "phrase_weights": phrase_weights,
        "active_weights": {k: round(v, 4) for k, v in active_weights.items()},
        "terms_detail": terms_detail,
        "prf_count": prf_count,
        "click_count": click_count,
        "exp_count": exp_count,
        "llm_count": llm_count,
    }


def build_rm3_query(
    term_weights: dict[str, float],
    k: int,
    phrase_weights: dict[str, float] | None = None,
    topic: str | None = None,
    domain: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    sort: str = "relevance",
    hard_filter_words: list[str] | None = None,
    boost_scale: float = 10.0,
    phrase_boost_factor: float = 0.5,
) -> dict:
    """Build Stage-2 Weighted BM25 OpenSearch DSL query from Modified RM3 term weights."""
    should_clauses: list[dict] = []

    for stem, weight in term_weights.items():
        boost = round(max(float(weight) * float(boost_scale), 0.001), 4)
        should_clauses.append({
            "match": {
                "processed_text": {
                    "query": stem,
                    "boost": boost,
                }
            }
        })

    # Auxiliary phrase cohesion boost for multi-word LLM terms (on title and desc)
    for phrase, p_weight in (phrase_weights or {}).items():
        p_boost = round(max(float(p_weight) * float(boost_scale) * float(phrase_boost_factor), 0.001), 4)
        should_clauses.append({
            "match_phrase": {
                "title": {
                    "query": phrase,
                    "boost": p_boost,
                }
            }
        })
        should_clauses.append({
            "match_phrase": {
                "desc": {
                    "query": phrase,
                    "boost": p_boost,
                }
            }
        })

    filters = _build_hard_filters(
        topic=topic,
        domain=domain,
        date_from=date_from,
        date_to=date_to,
        hard_filter_words=hard_filter_words,
    )

    body: dict = {
        "size": k,
        "query": {
            "bool": {
                "should": should_clauses,
                "minimum_should_match": 1,
                "filter": filters,
            }
        },
        "_source": _SOURCE_FIELDS,
    }
    if sort == "date":
        body["sort"] = [{"date": "desc"}, "_score"]
    return body


def search_rm3(
    base_query: str,
    k: int = 200,
    candidate_results: list[dict] | None = None,
    clicked_docs: list[dict] | None = None,
    exp_filter_words: list[str] | None = None,
    hard_filter_words: list[str] | None = None,
    llm_words: list[str] | None = None,
    excluded_stems: list[str] | set[str] | None = None,
    rm3_config: dict | None = None,
    topic: str | None = None,
    domain: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    sort: str = "relevance",
    use_prf: bool = True,
) -> tuple[list[dict], dict]:
    """
    Execute the Two-Stage Modified RM3 Relevance Feedback search:
      1. If candidate_results is None, runs Stage-1 BM25 retrieval.
      2. Estimates the interpolated Modified RM3 model theta'_Q.
      3. Runs Stage-2 Weighted BM25 expansion query in OpenSearch.
    Returns: (results, rm3_info)
    """
    processed_query = preprocess_text(base_query)
    if not processed_query:
        return [], {}

    cfg = {**DEFAULT_RM3_CONFIG, **(rm3_config or {})}

    stage1_docs = candidate_results
    if stage1_docs is None:
        stage1_docs = search(
            base_query,
            k=k,
            topic=topic,
            domain=domain,
            date_from=date_from,
            date_to=date_to,
            sort="relevance",
            filter_words=hard_filter_words,
        )

    rm3_info = compute_modified_rm3(
        base_query=base_query,
        candidate_docs=stage1_docs or [],
        clicked_docs=clicked_docs,
        exp_filter_words=exp_filter_words,
        llm_words=llm_words,
        excluded_stems=excluded_stems,
        rm3_config=cfg,
        use_prf=use_prf,
    )

    if not rm3_info.get("term_weights"):
        return stage1_docs or [], rm3_info

    body = build_rm3_query(
        term_weights=rm3_info["term_weights"],
        k=k,
        phrase_weights=rm3_info.get("phrase_weights"),
        topic=topic,
        domain=domain,
        date_from=date_from,
        date_to=date_to,
        sort=sort,
        hard_filter_words=hard_filter_words,
        boost_scale=float(cfg["boost_scale"]),
        phrase_boost_factor=float(cfg["phrase_boost_factor"]),
    )
    response = client.search(index=INDEX_NAME, body=body)
    return _parse_hits(response), rm3_info


def get_top_words(query, results, n=10, exclude_words=None):
    """
    Return top-n frequent non-query words from retrieved titles and descriptions.
    Optionally excludes already-pinned filter words and applied LLM words (by stem).
    """
    excluded_stems = set(preprocess_text(query).split())
    for extra in exclude_words or []:
        excluded_stems.update(preprocess_text(str(extra)).split())

    stem_counts = Counter()
    word_forms = defaultdict(Counter)

    for r in results:
        text = f"{r.get('title') or ''} {r.get('desc') or ''}".lower()
        text = re.sub(r"http\S+|www\S+", " ", text)
        for token in re.findall(r"[a-z0-9]+", text):
            if token in STOP_WORDS or len(token) <= 1 or token.isdigit():
                continue
            stem = STEMMER.stem(token)
            if stem not in excluded_stems:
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


def run_test_queries(k, use_rm3=False):
    RESULTS_DIR.mkdir(exist_ok=True)
    rows = []
    for q in TEST_QUERIES:
        if use_rm3:
            results, _ = search_rm3(q, k=k, use_prf=True)
        else:
            results = search(q, k=k)
        print_results(q, results)
        for r in results:
            rows.append({"query": q, **{key: val for key, val in r.items() if key != "processed_text"}})
    filename = "rm3_prf_results.csv" if use_rm3 else "bm25_baseline_results.csv"
    out = RESULTS_DIR / filename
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
    parser.add_argument("--words", nargs="+", default=[], help="hard AND filter words")
    parser.add_argument("--llm", nargs="+", default=[], help="LLM suggested query terms for RM3")
    parser.add_argument("--rm3", action="store_true", help="run Modified RM3 relevance feedback")
    parser.add_argument("-fw", "--filterwords", action="store_true", help="pick from top 10 words")
    parser.add_argument("--test", action="store_true", help="run built-in test queries")
    args = parser.parse_args()

    if args.test:
        run_test_queries(args.k, use_rm3=args.rm3)
    elif args.query:
        selected = list(args.words)
        if args.rm3 or args.llm:
            results, rm3_info = search_rm3(
                args.query,
                k=args.k,
                hard_filter_words=selected,
                llm_words=args.llm,
                topic=args.topic,
                domain=args.domain,
                date_from=args.date_from,
                date_to=args.date_to,
                sort=args.sort,
            )
            print_results(args.query, results, selected)
            print("\nModified RM3 Active Weights:", rm3_info.get("active_weights"))
            top_exp = ", ".join(
                f"{t['display']}:{t['weight']:.3f}"
                for t in rm3_info.get("terms_detail", [])[:12]
            )
            print("Top Expanded Terms:", top_exp)
        else:
            results = search(
                args.query,
                k=args.k,
                topic=args.topic,
                domain=args.domain,
                date_from=args.date_from,
                date_to=args.date_to,
                sort=args.sort,
                filter_words=selected,
            )
            print_results(args.query, results, selected)

        top_words = get_top_words(args.query, results, n=10)
        print_top_words(top_words, selected)

        if args.filterwords and top_words:
            picks = input("\nSelect word numbers (e.g. 1 3): ").split()
            chosen = [
                top_words[int(p) - 1]["word"]
                for p in picks
                if p.isdigit() and 1 <= int(p) <= len(top_words)
            ]
            if chosen:
                if args.rm3:
                    results, rm3_info = search_rm3(
                        args.query,
                        k=args.k,
                        candidate_results=results,
                        exp_filter_words=chosen,
                        hard_filter_words=selected,
                        llm_words=args.llm,
                        topic=args.topic,
                        domain=args.domain,
                        date_from=args.date_from,
                        date_to=args.date_to,
                        sort=args.sort,
                    )
                    print_results(args.query, results, chosen)
                else:
                    selected = list(dict.fromkeys(selected + chosen))
                    results = search(
                        args.query,
                        k=args.k,
                        topic=args.topic,
                        domain=args.domain,
                        date_from=args.date_from,
                        date_to=args.date_to,
                        sort=args.sort,
                        filter_words=selected,
                    )
                    print_results(args.query, results, selected)
                print_top_words(top_words, chosen)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
