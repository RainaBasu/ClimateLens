"""
Shared searching history and result click-tracking utilities for ClimateAction.

Uses a lightweight local HTTP redirector (cached once per Streamlit server process)
bound to 0.0.0.0 (with dynamic host resolution from the active browser request) so
clicking any external result link in query_results.py records the clicked website
number(s) for that search record across local and LAN laptops without reloading Streamlit.
"""
import datetime
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import streamlit as st


def _resolve_request_hostname() -> str:
    """Resolve the active hostname from Streamlit request headers for portable URLs."""
    try:
        ctx = getattr(st, "context", None)
        headers = getattr(ctx, "headers", None) if ctx is not None else None
        if headers:
            raw_host = (
                headers.get("X-Forwarded-Host")
                or headers.get("x-forwarded-host")
                or headers.get("Host")
                or headers.get("host")
                or ""
            )
            raw_host = raw_host.split(",")[0].strip()
            if raw_host:
                parsed = urlparse(f"http://{raw_host}")
                if parsed.hostname:
                    host = parsed.hostname
                    if ":" in host and not host.startswith("["):
                        host = f"[{host}]"
                    return host
    except Exception:
        pass
    return "127.0.0.1"


class ClickTracker:
    """Thread-safe store for history IDs, result URLs, and clicked website numbers."""

    def __init__(self):
        self._lock = threading.Lock()
        self._next_id = 1
        self._clicked_ranks: dict[int, list[int]] = {}
        self._url_map: dict[tuple[int, int], str] = {}
        self._server: ThreadingHTTPServer | None = None
        self._port: int | None = None
        self._start_redirect_server()

    def _start_redirect_server(self):
        tracker = self

        class ClickRedirectHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                parsed = urlparse(self.path)
                if parsed.path != "/click":
                    self.send_response(404)
                    self.end_headers()
                    return

                params = parse_qs(parsed.query)
                try:
                    hid = int(params.get("hid", [""])[0])
                    rank = int(params.get("rank", [""])[0])
                except (ValueError, IndexError):
                    self.send_response(400)
                    self.end_headers()
                    return

                target_url = tracker.get_registered_url(hid, rank)
                if not target_url:
                    self.send_response(404)
                    self.end_headers()
                    return

                # Ignore browser speculative prefetch requests when recording clicks
                purpose = (
                    self.headers.get("Sec-Purpose", "")
                    + " "
                    + self.headers.get("Purpose", "")
                    + " "
                    + self.headers.get("X-Purpose", "")
                ).lower()
                if "prefetch" not in purpose and "preview" not in purpose:
                    tracker.record_click(hid, rank)

                self.send_response(302)
                self.send_header("Location", target_url)
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
                self.send_header("Pragma", "no-cache")
                self.end_headers()

            def do_HEAD(self):
                self.send_response(200)
                self.end_headers()

            def log_message(self, format, *args):
                # Suppress per-request stderr logs
                return

        configured_port = int(os.getenv("CLICK_TRACKER_PORT", "0") or "0")
        for bind_host in ("0.0.0.0", "127.0.0.1"):
            try:
                self._server = ThreadingHTTPServer((bind_host, configured_port), ClickRedirectHandler)
                self._port = self._server.server_address[1]
                thread = threading.Thread(target=self._server.serve_forever, daemon=True)
                thread.start()
                return
            except OSError:
                continue

        self._server = None
        self._port = None

    def next_history_id(self) -> int:
        with self._lock:
            hid = self._next_id
            self._next_id += 1
            return hid

    def register_results(self, history_id: int, results: list[dict]):
        with self._lock:
            self._clicked_ranks[history_id] = []
            for idx, item in enumerate(results, start=1):
                raw_url = str(item.get("url") or "").strip()
                if raw_url.startswith(("http://", "https://")):
                    self._url_map[(history_id, idx)] = raw_url

    def get_registered_url(self, history_id: int, result_idx: int) -> str | None:
        with self._lock:
            return self._url_map.get((history_id, result_idx))

    def get_tracked_url(self, history_id: int | None, result_idx: int, raw_url: str) -> str:
        """Build a portable click-tracking redirect URL without hardcoding a single laptop IP."""
        if (
            self._port is None
            or history_id is None
            or not raw_url.startswith(("http://", "https://"))
        ):
            return raw_url

        with self._lock:
            if (history_id, result_idx) not in self._url_map:
                self._url_map[(history_id, result_idx)] = raw_url

        override_base = os.getenv("CLICK_TRACKER_BASE_URL", "").strip().rstrip("/")
        if override_base:
            return f"{override_base}/click?hid={history_id}&rank={result_idx}"

        hostname = _resolve_request_hostname()
        return f"http://{hostname}:{self._port}/click?hid={history_id}&rank={result_idx}"

    def record_click(self, history_id: int, result_idx: int):
        """Record the clicked website rank/number for the given search history record."""
        with self._lock:
            self._clicked_ranks.setdefault(history_id, []).append(result_idx)

    def get_clicked_websites(self, history_id: int) -> list[int]:
        """Return all clicked website numbers for the given search history record."""
        with self._lock:
            return list(self._clicked_ranks.get(history_id, []))

    def get_click_count(self, history_id: int) -> int:
        with self._lock:
            return len(self._clicked_ranks.get(history_id, []))

    def clear_history_ids(self, history_ids: list[int]):
        id_set = set(history_ids)
        with self._lock:
            for hid in id_set:
                self._clicked_ranks.pop(hid, None)
            stale_keys = [k for k in self._url_map if k[0] in id_set]
            for key in stale_keys:
                self._url_map.pop(key, None)


@st.cache_resource
def get_click_tracker() -> ClickTracker:
    """Return the process-wide ClickTracker singleton."""
    return ClickTracker()


def format_date_range(date_from: str | None, date_to: str | None) -> str:
    """Format FROM/TO date filters into a display string."""
    if not date_from and not date_to:
        return "All dates"
    return f"{date_from or 'earliest'} to {date_to or 'latest'}"


def format_clicked_websites(clicked_websites: list[int]) -> str:
    """Format clicked website ranks as '[1.] [3.] [6.]' (or 'None' if empty)."""
    if not clicked_websites:
        return "None"
    return " ".join(f"[{rank}.]" for rank in clicked_websites)


def record_search_history(
    base_query: str,
    filter_words: list[str],
    date_from: str | None,
    date_to: str | None,
    results: list[dict],
) -> int:
    """Append a new search record to session state and register its result links."""
    if "search_history" not in st.session_state:
        st.session_state["search_history"] = []

    tracker = get_click_tracker()
    history_id = tracker.next_history_id()
    tracker.register_results(history_id, results)

    entry = {
        "id": history_id,
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "query_words": base_query.strip(),
        "filter_words": list(filter_words),
        "date_from": date_from,
        "date_to": date_to,
        "date_range": format_date_range(date_from, date_to),
        "total_results": len(results),
        "clicked_websites": [],
        "click_count": 0,
    }
    st.session_state["search_history"].append(entry)
    st.session_state["active_history_id"] = history_id
    return history_id


def sync_history_click_counts() -> list[dict]:
    """Refresh clicked website lists on all recorded histories from ClickTracker."""
    history = st.session_state.get("search_history", [])
    tracker = get_click_tracker()
    for entry in history:
        hid = entry.get("id")
        if hid is not None:
            clicked = tracker.get_clicked_websites(hid)
            entry["clicked_websites"] = clicked
            entry["click_count"] = len(clicked)
        elif "clicked_websites" not in entry:
            entry["clicked_websites"] = []
    return history


def get_total_accumulated_clicks(history_entries: list[dict]) -> int:
    """Return the total number of clicked websites across all recorded searches."""
    return sum(len(entry.get("clicked_websites", [])) for entry in history_entries)


def clear_search_history():
    """Clear all recorded searching histories and reset their tracked website clicks."""
    history = st.session_state.get("search_history", [])
    history_ids = [entry["id"] for entry in history if "id" in entry]
    if history_ids:
        get_click_tracker().clear_history_ids(history_ids)
    st.session_state["search_history"] = []
    st.session_state["active_history_id"] = None


def format_history_as_txt(history_entries: list[dict]) -> str:
    """Format all searching history records and clicked websites as a plain-text (.txt) report."""
    exported_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "ClimateAction - Searching History",
        f"Exported                : {exported_at}",
        f"Total Recorded Searches : {len(history_entries)}",
        "=" * 64,
        "",
    ]

    for idx, entry in enumerate(history_entries, start=1):
        filter_str = ", ".join(entry.get("filter_words", [])) or "None"
        clicked_str = format_clicked_websites(entry.get("clicked_websites", []))
        lines.extend(
            [
                f"Search #{idx}",
                f"Date & Time             : {entry.get('timestamp', '-')}",
                f"Query Words             : {entry.get('query_words', '-')}",
                f"Filter Words            : {filter_str}",
                f"Date Range              : {entry.get('date_range', 'All dates')}",
                f"Total Query Results     : {entry.get('total_results', 0)}",
                f"Website Clicks          : {clicked_str}",
                "-" * 64,
            ]
        )

    return "\n".join(lines) + "\n"
