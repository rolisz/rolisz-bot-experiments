from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .dataset import SYSTEM_PROMPT


TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
HISTORICAL_CONTEXT_MESSAGES = 12
MIN_HISTORICAL_CONTEXT_MESSAGES = 10


@dataclass(frozen=True)
class Match:
    score: float
    record: dict[str, object]


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.casefold())


def conversation_label(conversation: str) -> str:
    return conversation.replace("_", " ").strip().title() or "Other person"


def context_items(
    record: dict[str, object], max_messages: int | None = HISTORICAL_CONTEXT_MESSAGES
) -> list[dict[str, object]]:
    context = record.get("full_context") or record.get("context", [])
    if not isinstance(context, list):
        return []
    items = [item for item in context if isinstance(item, dict)]
    if max_messages is not None:
        return items[-max_messages:]
    return items


def context_text(record: dict[str, object]) -> str:
    return "\n".join(str(item.get("content", "")) for item in context_items(record))


def format_transcript(items: list[dict[str, object]], other_person: str) -> str:
    lines: list[str] = []
    for item in items:
        content = str(item.get("content", "")).strip()
        if not content:
            continue
        speaker = (
            "Roland (you)"
            if item.get("role") == "assistant"
            else f"{other_person} (other person)"
        )
        lines.append(f"{speaker}: {content}")
    return "\n".join(lines)


def load_training_records(
    path: Path, conversation: str | None = None
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record.get("split") != "train":
                continue
            if conversation and record.get("conversation") != conversation:
                continue
            records.append(record)
    return records


def retrieve(records: list[dict[str, object]], query: str, limit: int) -> list[Match]:
    query_terms = Counter(tokenize(query))
    if not query_terms:
        return []

    document_terms = [Counter(tokenize(context_text(record))) for record in records]
    document_frequency: Counter[str] = Counter()
    for terms in document_terms:
        document_frequency.update(terms.keys())

    document_count = max(1, len(records))
    scored: list[Match] = []
    for record, terms in zip(records, document_terms, strict=True):
        score = 0.0
        length = sum(terms.values()) or 1
        for term, query_count in query_terms.items():
            if term not in terms:
                continue
            inverse_frequency = math.log(
                1.0 + (document_count + 1) / (document_frequency[term] + 1)
            )
            score += query_count * (terms[term] / math.sqrt(length)) * inverse_frequency
        if score:
            scored.append(Match(score=score, record=record))

    scored.sort(key=lambda item: item.score, reverse=True)
    return scored[:limit]


def build_prompt(
    matches: list[Match],
    query: str,
    *,
    current_context: list[dict[str, object]] | None = None,
    conversation: str = "",
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    total = len(matches)
    for index, match in enumerate(reversed(matches), start=1):
        record_conversation = str(match.record.get("conversation", conversation))
        other_person = conversation_label(record_conversation)
        historical_items = [
            *context_items(match.record),
            {"role": "assistant", "content": str(match.record.get("response", ""))},
        ]
        transcript = format_transcript(historical_items, other_person)
        if not transcript:
            continue
        messages.append(
            {
                "role": "user",
                "content": (
                    f"### FEW-SHOT EXAMPLE {index} OF {total} — HISTORICAL EXAMPLE ONLY\n"
                    "<historical_transcript>\n"
                    f"{transcript}\n"
                    "</historical_transcript>"
                ),
            }
        )

    other_person = conversation_label(conversation)
    live_context = current_context or [{"role": "user", "content": query}]
    live_transcript = format_transcript(live_context, other_person)
    messages.append(
        {
            "role": "user",
            "content": (
                "### CURRENT CONVERSATION — REPLY TO THIS ONLY\n"
                "This is the live conversation. Write Roland's next reply to it; do not "
                "continue any historical example.\n\n"
                "<current_transcript>\n"
                f"{live_transcript}\n"
                "</current_transcript>\n\n"
                "Write only Roland's next WhatsApp message or short message burst."
            ),
        }
    )
    return messages
