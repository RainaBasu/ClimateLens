"""
Independent LLM helper for ClimateAction textual summarization and
relevance-focused query expansion for the Modified RM3 Relevance Feedback Model.

Setup:
1. Manually install Ollama - https://ollama.com/download
2. pip install ollama
3. ollama pull gemma3:4b-it-qat
4. Standalone test: python llm.py
"""
from __future__ import annotations

import re
from pathlib import Path

try:
    import ollama
except ImportError:  # pragma: no cover - surfaced clearly at runtime in UI/CLI
    ollama = None

DEFAULT_MODEL = "gemma3:4b-it-qat"
DEFAULT_MAX_CHARS = 6000
DEFAULT_NUM_CTX = 4096
DEFAULT_NUM_PREDICT = 240
DEFAULT_KEEP_ALIVE = "10m"


def prepare_prompt_text(document_text: str, max_chars: int = DEFAULT_MAX_CHARS) -> str:
    """Compact whitespace and evenly sample descriptions to keep CPU prompt eval fast."""
    cleaned = document_text.strip()
    if not cleaned:
        return ""

    paragraphs = [
        " ".join(p.split())
        for p in re.split(r"\n\s*\n|\n", cleaned)
        if p.strip()
    ]
    joined = "\n".join(paragraphs)
    if len(joined) <= max_chars:
        return joined

    selected: list[str] = []
    total_len = 0
    count = len(paragraphs)
    if count == 1:
        return joined[:max_chars].rsplit(" ", 1)[0]

    avg_len = max(1, len(joined) // count)
    target_n = max(1, min(count, max_chars // min(avg_len, 250)))
    step = count / target_n
    indices = sorted({min(count - 1, int(i * step)) for i in range(target_n)})

    for idx in indices:
        chunk = paragraphs[idx]
        if len(chunk) > 320:
            chunk = chunk[:320].rsplit(" ", 1)[0]
        addition = len(chunk) + (1 if selected else 0)
        if total_len + addition > max_chars:
            break
        selected.append(chunk)
        total_len += addition

    return "\n".join(selected) if selected else joined[:max_chars]


def prepare_rm3_prompt_text(
    search_results: list[dict],
    clicked_docs: list[dict] | None = None,
    base_query: str = "",
    max_clicked: int = 5,
    max_prf: int = 10,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> tuple[str, int, int]:
    """
    Build relevance-focused LLM context for Modified RM3:
      1. Prioritize up to `max_clicked` (default 5) clicked / marked-relevant docs.
      2. Fill with up to `max_prf` (default 10) top-ranked PRF results (excluding duplicates).
    Returns: (prepared_text, clicked_used_count, prf_used_count)
    """
    lines: list[str] = []
    seen_ids: set[str] = set()
    total_len = 0
    clicked_used = 0
    prf_used = 0

    def _format_doc(doc: dict, tag: str) -> str:
        title = " ".join(str(doc.get("title") or "").split())
        desc = " ".join(str(doc.get("desc") or "").split())
        if len(desc) > 340:
            desc = desc[:340].rsplit(" ", 1)[0] + "..."
        if title and desc:
            return f"{tag} {title} — {desc}"
        return f"{tag} {title or desc}".strip()

    def _doc_key(doc: dict) -> str:
        return str(doc.get("doc_id") or doc.get("url") or doc.get("title") or "")

    # 1. Clicked / explicitly marked relevant documents first
    for doc in (clicked_docs or [])[:max_clicked]:
        key = _doc_key(doc)
        if key and key in seen_ids:
            continue
        chunk = _format_doc(doc, "[RELEVANT]")
        if not chunk or chunk == "[RELEVANT]":
            continue
        addition = len(chunk) + (1 if lines else 0)
        if total_len + addition > max_chars:
            break
        lines.append(chunk)
        total_len += addition
        clicked_used += 1
        if key:
            seen_ids.add(key)

    # 2. Top-M PRF documents next
    for rank_idx, doc in enumerate(search_results or [], start=1):
        if prf_used >= max_prf:
            break
        key = _doc_key(doc)
        if key and key in seen_ids:
            continue
        chunk = _format_doc(doc, f"[TOP-{rank_idx}]")
        if not chunk or chunk == f"[TOP-{rank_idx}]":
            continue
        addition = len(chunk) + (1 if lines else 0)
        if total_len + addition > max_chars:
            break
        lines.append(chunk)
        total_len += addition
        prf_used += 1
        if key:
            seen_ids.add(key)

    return "\n".join(lines), clicked_used, prf_used


def _clean_word_list(raw_words: str, max_words: int = 12) -> list[str]:
    """Normalize, clean, and deduplicate comma-separated suggested query words."""
    cleaned = raw_words.replace("*", "").replace("`", "").strip()
    candidates = re.split(r"[,;\n]+", cleaned)

    words: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        token = re.sub(r"^\s*(?:\d+[\.\)]\s*|[-•]\s*)", "", item).strip()
        token = token.strip("\"'()[]{}.: ")
        token = " ".join(token.split())
        if not token or len(token) > 40 or len(token.split()) > 3:
            continue
        key = token.lower()
        if key not in seen:
            seen.add(key)
            words.append(token)
        if len(words) >= max_words:
            break
    return words


def parse_llm_response(raw_text: str, max_words: int = 12) -> tuple[str, list[str]]:
    """Parse structured SUMMARY / WORDS output with fallback handling."""
    text = (raw_text or "").strip()
    if not text:
        return "", []

    match = re.search(
        r"SUMMARY\s*:\s*(.*?)\s*(?:WORDS|QUERY\s*WORDS)\s*:\s*(.*)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if match:
        summary = " ".join(match.group(1).strip().split())
        words = _clean_word_list(match.group(2), max_words=max_words)
        return summary, words

    numbered = re.search(
        r"(?:1[\.\)]\s*)(.*?)(?:\n+\s*2[\.\)]\s*)(.*)",
        text,
        flags=re.DOTALL,
    )
    if numbered:
        summary = " ".join(numbered.group(1).strip().split())
        words = _clean_word_list(numbered.group(2), max_words=max_words)
        return summary, words

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 2 and "," in lines[-1]:
        summary = " ".join(lines[:-1])
        words = _clean_word_list(lines[-1], max_words=max_words)
        return summary, words

    return text, []


def summarize_and_suggest_words(
    document_text: str = "",
    model: str = DEFAULT_MODEL,
    max_chars: int = DEFAULT_MAX_CHARS,
    max_words: int = 12,
    base_query: str = "",
    search_results: list[dict] | None = None,
    clicked_docs: list[dict] | None = None,
    max_clicked: int = 5,
    max_prf: int = 10,
) -> dict[str, object]:
    """
    Summarize top/clicked climate results and suggest ranked query expansion words
    ordered most-to-least relevant for Modified RM3 rank-decay weighting.
    """
    if ollama is None:
        raise RuntimeError(
            "The 'ollama' Python package is not installed. Run: pip install ollama"
        )

    clicked_used = 0
    prf_used = 0
    if search_results is not None or clicked_docs:
        prepared_text, clicked_used, prf_used = prepare_rm3_prompt_text(
            search_results=search_results or [],
            clicked_docs=clicked_docs or [],
            base_query=base_query,
            max_clicked=max_clicked,
            max_prf=max_prf,
            max_chars=max_chars,
        )
        if not prepared_text and document_text:
            prepared_text = prepare_prompt_text(document_text, max_chars=max_chars)
    else:
        prepared_text = prepare_prompt_text(document_text, max_chars=max_chars)

    if not prepared_text:
        return {
            "summary": "",
            "suggested_words": [],
            "raw_response": "",
            "clicked_used": 0,
            "prf_used": 0,
        }

    query_context = f'User query: "{base_query.strip()}"\n' if base_query.strip() else ""
    prompt = (
        f"{query_context}"
        "Analyze the prioritized climate search results below ([RELEVANT] are user-selected articles, "
        "[TOP-N] are top-ranked results). Reply ONLY in this exact 2-line format with no intro, "
        "no markdown, and no numbering:\n"
        "SUMMARY: <concise plain-English summary in at most 100 words>\n"
        f"WORDS: <{max_words} distinct 1-to-2 word search query expansion terms ordered from MOST "
        "relevant to LEAST relevant for refining this search, separated by commas>\n\n"
        f"Documents:\n{prepared_text}"
    )

    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={
            "num_ctx": DEFAULT_NUM_CTX,
            "num_predict": DEFAULT_NUM_PREDICT,
            "temperature": 0.2,
            "top_p": 0.9,
            "repeat_penalty": 1.1,
        },
        keep_alive=DEFAULT_KEEP_ALIVE,
    )

    raw_content = response["message"]["content"]
    summary, suggested_words = parse_llm_response(raw_content, max_words=max_words)
    return {
        "summary": summary,
        "suggested_words": suggested_words,
        "raw_response": raw_content,
        "clicked_used": clicked_used,
        "prf_used": prf_used,
    }


if __name__ == "__main__":
    sample_path = Path(__file__).resolve().parent / "query_results_desc.txt"
    if not sample_path.exists():
        sample_path = Path("llm_test.txt")

    with open(sample_path, "r", encoding="utf-8") as f:
        doc_text = f.read()

    output = summarize_and_suggest_words(doc_text)
    print("SUMMARY:\n", output["summary"])
    print("\nSUGGESTED WORDS:\n", ", ".join(output["suggested_words"]))
