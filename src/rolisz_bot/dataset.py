from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
from statistics import median

from .whatsapp import Message, ParseResult, build_sessions, messages_to_turns, parse_whatsapp_file


@dataclass
class Example:
    id: str
    conversation: str
    source: str
    source_line: int
    session_started_at: str
    target_at: str
    context: list[dict[str, str]]
    full_context: list[dict[str, str]]
    response: str
    response_delay_seconds: float
    media_in_context: bool
    split: str = "train"

    def to_record(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class ConversationStats:
    source: str
    parsed_messages: int
    roland_messages: int
    other_messages: int
    system_events: int
    preamble_lines: int
    continuation_lines: int
    sessions: int
    turns: int
    examples: int
    senders: dict[str, int]
    first_message: str
    last_message: str
    median_roland_chars: int


SYSTEM_PROMPT = (
    "Write only Roland Szabo's next WhatsApp message or short message burst. "
    "Continue naturally from the full transcript. Match Roland's exact brevity, slang, "
    "spelling (including mistakes), emoji use, language switching, and diacritics habits. "
    "Do not normalize or correct his writing; in particular, do not add diacritics where "
    "Roland would omit them. Do not summarize, explain, or turn the reply into polished "
    "assistant prose. Use only details supported by the conversation, and return the reply "
    "without analysis or quotation marks."
)


def conversation_name(path: Path) -> str:
    name = path.stem.lower().replace(" ", "_")
    if name.startswith("whatsapp_chat_with_"):
        name = name.removeprefix("whatsapp_chat_with_")
    for suffix in ("_chat_4", "_chat_3", "_chat"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return name


def _example_id(source: str, source_line: int, response: str) -> str:
    raw = f"{source}:{source_line}:{response}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


MEDIA_PLACEHOLDERS = {"media": "[media]", "call": "[call]"}
PLACEHOLDER_TEXTS = frozenset(MEDIA_PLACEHOLDERS.values())


def _with_media_placeholders(parsed: ParseResult) -> list[Message]:
    """Interleave omitted media and calls as visible placeholder messages."""
    placeholders = [
        Message(
            timestamp=event.timestamp,
            sender=event.sender,
            text=MEDIA_PLACEHOLDERS[event.kind],
            source=event.source,
            source_line=event.source_line,
        )
        for event in parsed.media_events or []
    ]
    # A captioned photo is one export line: show the placeholder before its caption.
    return sorted(
        [*parsed.messages, *placeholders],
        key=lambda message: (
            message.timestamp,
            message.source_line,
            message.text not in PLACEHOLDER_TEXTS,
        ),
    )


def make_examples(
    parsed: ParseResult,
    self_name: str,
    context_turns: int,
    session_hours: float,
    include_media: bool = False,
) -> tuple[list[Example], int, int]:
    messages = _with_media_placeholders(parsed) if include_media else parsed.messages
    sessions = build_sessions(messages, session_gap=timedelta(hours=session_hours))
    examples: list[Example] = []
    total_turns = 0

    for session in sessions:
        turns = messages_to_turns(session)
        total_turns += len(turns)
        for index, turn in enumerate(turns):
            if turn.sender != self_name or index == 0:
                continue
            # Roland's own placeholders stay visible as context for later turns,
            # but a reply target is only what he actually typed.
            response = "\n".join(
                line for line in turn.text.splitlines() if line not in PLACEHOLDER_TEXTS
            ).strip()
            if not response:
                continue
            full_preceding = turns[max(0, index - context_turns) : index]
            if not any(item.sender != self_name for item in full_preceding):
                continue
            # Chat datasets are easiest to consume when the visible exchange
            # begins with the other speaker rather than with an orphaned prior
            # assistant message from the middle of a session.
            first_external = next(
                item_index
                for item_index, item in enumerate(full_preceding)
                if item.sender != self_name
            )
            preceding = full_preceding[first_external:]
            full_context = [
                {
                    "role": "assistant" if item.sender == self_name else "user",
                    "content": item.text,
                }
                for item in full_preceding
            ]
            context = [
                {
                    "role": "assistant" if item.sender == self_name else "user",
                    "content": item.text,
                }
                for item in preceding
            ]
            media_events = parsed.media_events or []
            media_in_context = any(
                full_preceding[0].started_at <= event.timestamp < turn.started_at
                for event in media_events
            )
            source_line = next(
                (
                    message.source_line
                    for message in session
                    if message.timestamp == turn.started_at
                    and message.sender == turn.sender
                ),
                0,
            )
            examples.append(
                Example(
                    id=_example_id(turn.source, source_line, response),
                    conversation=conversation_name(Path(turn.source)),
                    source=turn.source,
                    source_line=source_line,
                    session_started_at=session[0].timestamp.isoformat(),
                    target_at=turn.started_at.isoformat(),
                    context=context,
                    full_context=full_context,
                    response=response,
                    response_delay_seconds=(
                        turn.started_at - full_preceding[-1].ended_at
                    ).total_seconds(),
                    media_in_context=media_in_context,
                )
            )
    return examples, len(sessions), total_turns


def assign_chronological_splits(
    examples: list[Example], validation_fraction: float, test_fraction: float = 0.0
) -> None:
    by_conversation: dict[str, dict[str, list[Example]]] = {}
    for example in examples:
        by_conversation.setdefault(example.conversation, {}).setdefault(
            example.session_started_at, []
        ).append(example)

    for sessions in by_conversation.values():
        session_keys = sorted(sessions)
        if len(session_keys) < 2:
            continue
        test_count = (
            max(1, math.ceil(len(session_keys) * test_fraction))
            if test_fraction > 0 and len(session_keys) >= 3
            else 0
        )
        validation_count = max(1, math.ceil(len(session_keys) * validation_fraction))
        # Always retain at least one complete session for training.
        while validation_count + test_count >= len(session_keys):
            if validation_count > 1:
                validation_count -= 1
            elif test_count > 0:
                test_count -= 1
            else:
                break
        test_sessions = set(session_keys[-test_count:]) if test_count else set()
        validation_end = len(session_keys) - test_count if test_count else len(session_keys)
        validation_start = validation_end - validation_count
        validation_sessions = set(session_keys[validation_start:validation_end])
        for session_key in validation_sessions:
            for example in sessions[session_key]:
                example.split = "validation"
        for session_key in test_sessions:
            for example in sessions[session_key]:
                example.split = "test"


def chat_record(example: Example) -> dict[str, object]:
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]
    messages.extend(example.context)
    messages.append({"role": "assistant", "content": example.response})
    return {"messages": messages}


def _quantile(values: list[int], fraction: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = round((len(ordered) - 1) * fraction)
    return ordered[index]


def _stats_for(
    path: Path,
    parsed: ParseResult,
    examples: list[Example],
    self_name: str,
    sessions: int,
    turns: int,
) -> ConversationStats:
    counts = Counter(message.sender for message in parsed.messages)
    roland_lengths = [
        len(message.text) for message in parsed.messages if message.sender == self_name
    ]
    return ConversationStats(
        source=path.name,
        parsed_messages=len(parsed.messages),
        roland_messages=counts.get(self_name, 0),
        other_messages=len(parsed.messages) - counts.get(self_name, 0),
        system_events=parsed.system_events,
        preamble_lines=parsed.preamble_lines,
        continuation_lines=parsed.continuation_lines,
        sessions=sessions,
        turns=turns,
        examples=len(examples),
        senders=dict(counts.most_common()),
        first_message=(
            min(message.timestamp for message in parsed.messages).isoformat()
            if parsed.messages
            else ""
        ),
        last_message=(
            max(message.timestamp for message in parsed.messages).isoformat()
            if parsed.messages
            else ""
        ),
        median_roland_chars=int(median(roland_lengths)) if roland_lengths else 0,
    )


def write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def dominance_capped_training_set(examples: list[Example]) -> list[Example]:
    """Cap a dominant conversation at the size of the second-largest one.

    Selection is evenly spaced across time so the cap does not silently turn
    into an old-messages-only dataset.
    """
    grouped: dict[str, list[Example]] = {}
    for example in examples:
        if example.split == "train":
            grouped.setdefault(example.conversation, []).append(example)
    if len(grouped) < 2:
        return [item for item in examples if item.split == "train"]

    sizes = sorted((len(items) for items in grouped.values()), reverse=True)
    cap = sizes[1]
    selected: list[Example] = []
    for items in grouped.values():
        ordered = sorted(items, key=lambda item: item.target_at)
        if len(ordered) <= cap:
            selected.extend(ordered)
            continue
        if cap == 1:
            selected.append(ordered[len(ordered) // 2])
            continue
        indexes = {
            round(position * (len(ordered) - 1) / (cap - 1))
            for position in range(cap)
        }
        selected.extend(ordered[index] for index in sorted(indexes))
    return sorted(selected, key=lambda item: (item.target_at, item.source_line))


def render_report(
    stats: list[ConversationStats], examples: list[Example], self_name: str
) -> str:
    total_messages = sum(item.parsed_messages for item in stats)
    total_self = sum(item.roland_messages for item in stats)
    train = [item for item in examples if item.split == "train"]
    validation = [item for item in examples if item.split == "validation"]
    test = [item for item in examples if item.split == "test"]
    capped_train = dominance_capped_training_set(examples)
    response_lengths = [len(item.response) for item in examples]

    lines = [
        "# WhatsApp dataset report",
        "",
        "Generated locally. Names and personal content were preserved in the derived dataset.",
        "",
        "## Summary",
        "",
        f"- Parsed messages: **{total_messages:,}**",
        f"- Messages from {self_name}: **{total_self:,}**",
        f"- Training examples: **{len(train):,}**",
        f"- Dominance-capped training examples: **{len(capped_train):,}**",
        f"- Validation examples: **{len(validation):,}**",
        f"- Final test examples: **{len(test):,}**",
        f"- Median target length: **{_quantile(response_lengths, 0.5)} characters**",
        f"- 90th percentile target length: **{_quantile(response_lengths, 0.9)} characters**",
        "- Split method: chronological by complete session within each conversation (train → validation → test)",
        "- System events and media-only messages: excluded",
        "- Media captions: retained",
        "",
        "## Per conversation",
        "",
        "| Source | Parsed | Roland | Sessions | Turns | Examples | Median Roland message | Range |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for item in stats:
        lines.append(
            f"| {item.source} | {item.parsed_messages:,} | {item.roland_messages:,} | "
            f"{item.sessions:,} | {item.turns:,} | {item.examples:,} | "
            f"{item.median_roland_chars} chars | {item.first_message[:10]}–{item.last_message[:10]} |"
        )

    lines.extend(
        [
            "",
            "## Dataset cautions",
            "",
            "- Conversation volume is uneven; the largest conversation can dominate a generic fine-tune.",
            "- `train_capped.jsonl` limits the largest conversation to the size of the second-largest while sampling across its full date range.",
            "- This dataset represents WhatsApp reply style, not long-form writing or spoken voice.",
            "- Private facts remain in the examples and may be memorized by a fine-tuned model.",
            "- Language labels are not inferred yet; multilingual and code-switched examples are preserved verbatim.",
            "- Inspect the validation set manually before using it for a blind evaluation.",
            "",
        ]
    )
    return "\n".join(lines)


def prepare_dataset(
    input_paths: list[Path],
    output_dir: Path,
    self_name: str = "Roland Szabo",
    context_turns: int = 12,
    session_hours: float = 6.0,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.0,
    include_media: bool = False,
) -> tuple[list[ConversationStats], list[Example]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    all_examples: list[Example] = []
    all_stats: list[ConversationStats] = []

    for path in sorted(input_paths):
        parsed = parse_whatsapp_file(path)
        examples, session_count, turn_count = make_examples(
            parsed=parsed,
            self_name=self_name,
            context_turns=context_turns,
            session_hours=session_hours,
            include_media=include_media,
        )
        all_examples.extend(examples)
        all_stats.append(
            _stats_for(
                path=path,
                parsed=parsed,
                examples=examples,
                self_name=self_name,
                sessions=session_count,
                turns=turn_count,
            )
        )

    assign_chronological_splits(all_examples, validation_fraction, test_fraction)
    all_examples.sort(key=lambda item: (item.target_at, item.source_line))

    write_jsonl(
        output_dir / "examples.jsonl",
        [example.to_record() for example in all_examples],
    )
    write_jsonl(
        output_dir / "train.jsonl",
        [chat_record(item) for item in all_examples if item.split == "train"],
    )
    write_jsonl(
        output_dir / "train_capped.jsonl",
        [chat_record(item) for item in dominance_capped_training_set(all_examples)],
    )
    write_jsonl(
        output_dir / "validation.jsonl",
        [chat_record(item) for item in all_examples if item.split == "validation"],
    )
    write_jsonl(
        output_dir / "valid.jsonl",
        [chat_record(item) for item in all_examples if item.split == "validation"],
    )
    write_jsonl(
        output_dir / "test.jsonl",
        [chat_record(item) for item in all_examples if item.split == "test"],
    )
    (output_dir / "report.md").write_text(
        render_report(all_stats, all_examples, self_name), encoding="utf-8"
    )
    return all_stats, all_examples

