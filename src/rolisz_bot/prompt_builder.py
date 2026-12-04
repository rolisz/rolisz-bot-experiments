from __future__ import annotations

import re

from .retrieval import (
    MIN_HISTORICAL_CONTEXT_MESSAGES,
    Match,
    build_prompt,
    context_items,
    conversation_label,
    format_transcript,
    retrieve,
)


CURRENT_CONTEXT_MESSAGES = 20
SPEAKER_LINE_RE = re.compile(r"^\s*([^:\n]{1,50}):\s*(.*)$")
SELF_NAMES = {"roland", "roland szabo", "me", "eu", "you"}


def parse_current_context(query: str, conversation: str) -> list[dict[str, object]]:
    other_name = conversation_label(conversation)
    other_aliases = {
        conversation.casefold().replace("_", " "),
        other_name.casefold(),
        "other",
        "other person",
        "them",
    }
    messages: list[dict[str, object]] = []
    recognized_speaker = False

    for raw_line in query.splitlines():
        match = SPEAKER_LINE_RE.match(raw_line)
        name = match.group(1).strip() if match else ""
        normalized = name.casefold()
        is_named_speaker = bool(
            match
            and (
                normalized in SELF_NAMES
                or normalized in other_aliases
                or (name.replace(" ", "").isalpha() and len(name) >= 2)
            )
        )
        if match and is_named_speaker:
            recognized_speaker = True
            messages.append(
                {
                    "role": "assistant" if normalized in SELF_NAMES else "user",
                    "content": match.group(2).strip(),
                }
            )
        elif messages:
            existing = str(messages[-1]["content"])
            messages[-1]["content"] = f"{existing}\n{raw_line}".strip()
        elif raw_line.strip():
            messages.append({"role": "user", "content": raw_line.strip()})

    if not recognized_speaker:
        return [{"role": "user", "content": query.strip()}]
    return [item for item in messages if str(item.get("content", "")).strip()][
        -CURRENT_CONTEXT_MESSAGES:
    ]


def build_interactive_prompt(
    records: list[dict[str, object]],
    query: str,
    conversation: str,
    limit: int,
) -> dict[str, object]:
    clean_query = query.strip()
    clean_conversation = conversation.strip()
    if not clean_query:
        raise ValueError("Enter an incoming message or context first.")
    if len(clean_query) > 20_000:
        raise ValueError("Context is too long; keep it under 20,000 characters.")
    if not clean_conversation:
        raise ValueError("Choose a conversation.")
    if not 1 <= limit <= 10:
        raise ValueError("Example count must be between 1 and 10.")

    conversation_records = [
        record
        for record in records
        if str(record.get("conversation", "")) == clean_conversation
        and len(context_items(record)) >= MIN_HISTORICAL_CONTEXT_MESSAGES
    ]
    if not conversation_records:
        raise ValueError(
            f"No {clean_conversation} examples have at least "
            f"{MIN_HISTORICAL_CONTEXT_MESSAGES} context messages."
        )

    current_context = parse_current_context(clean_query, clean_conversation)
    matches = retrieve(conversation_records, clean_query, limit)
    messages = build_prompt(
        matches,
        clean_query,
        current_context=current_context,
        conversation=clean_conversation,
    )
    other_person = conversation_label(clean_conversation)
    return {
        "conversation": clean_conversation,
        "query": clean_query,
        "currentContext": format_transcript(current_context, other_person),
        "currentMessageCount": len(current_context),
        "messages": messages,
        "retrieved": [_match_payload(match) for match in matches],
    }


def _match_payload(match: Match) -> dict[str, object]:
    conversation = str(match.record.get("conversation", ""))
    items = context_items(match.record)
    return {
        "id": match.record.get("id", ""),
        "score": round(match.score, 4),
        "targetAt": match.record.get("target_at", ""),
        "context": format_transcript(items, conversation_label(conversation)),
        "contextMessageCount": len(items),
        "response": match.record.get("response", ""),
    }
