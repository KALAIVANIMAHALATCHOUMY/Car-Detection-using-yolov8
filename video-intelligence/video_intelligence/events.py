"""Pure helpers for timestamped, searchable video event records."""

import re
from collections import Counter
from typing import Any

STOP_WORDS = {
    "a", "an", "and", "are", "at", "be", "by", "describe", "did", "do", "does",
    "for", "from", "happened", "how", "i", "in", "is", "it", "me", "of", "on",
    "or", "the", "this", "to", "was", "were", "what", "when", "where", "which",
    "who", "why", "with", "you", "your",
}


def format_timestamp(seconds: float) -> str:
    """Format a nonnegative video offset as total minutes and seconds."""
    total = max(0, int(seconds))
    return f"{total // 60:02d}:{total % 60:02d}"


def retrieve_relevant_events(question: str, events: list[dict[str, Any]], limit: int = 8) -> list[dict[str, Any]]:
    """Rank event records by query-term overlap; ties retain original time order."""
    terms = [term for term in re.findall(r"[a-z0-9]+", question.lower()) if term not in STOP_WORDS]
    if not terms:
        return []

    query_counts = Counter(terms)
    scored: list[tuple[int, int, dict[str, Any]]] = []
    for index, event in enumerate(events):
        text = " ".join(str(event.get(field, "")) for field in ("label", "description")).lower()
        words = Counter(re.findall(r"[a-z0-9]+", text))
        score = sum(min(count, words[term]) for term, count in query_counts.items())
        if score:
            scored.append((score, -index, event))

    scored.sort(reverse=True, key=lambda item: (item[0], item[1]))
    return [event for _, _, event in scored[: max(0, limit)]]
