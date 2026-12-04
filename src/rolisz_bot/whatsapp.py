from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path


BRACKET_HEADER_RE = re.compile(
    r"^[\u200e\u200f]?\[(?P<date>\d{2}\.\d{2}\.\d{4}), "
    r"(?P<time>\d{2}:\d{2}:\d{2})\] (?P<body>.*)$"
)
IOS_HEADER_RE = re.compile(
    r"^[\u200e\u200f]?(?P<date>\d{1,2}/\d{1,2}/\d{2,4}),\s*"
    r"(?P<time>\d{1,2}:\d{2}(?::\d{2})?(?:[\s\u00a0\u202f]*(?:AM|PM))?)"
    r"\s+-\s+(?P<body>.*)$",
    re.IGNORECASE,
)
MEDIA_ONLY_RE = re.compile(
    r"^(?:<\s*)?(?:image|video|audio|sticker|gif|document|contact card|media) "
    r"omitted(?:\s*>)?$",
    re.IGNORECASE,
)
MEDIA_SUFFIX_RE = re.compile(
    r"(?:\s*[\u200e\u200f])?(?:image|video|audio|sticker|gif|document|contact card|media) "
    r"omitted\s*$",
    re.IGNORECASE,
)
CALL_EVENT_RE = re.compile(
    r"^(?:missed )?(?:voice|video) call(?:,\s*(?:"
    r"\d+\s*(?:sec|min)|click to call back|answered on other device|no answer|ended"
    r"))?$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Message:
    timestamp: datetime
    sender: str
    text: str
    source: str
    source_line: int


@dataclass(frozen=True)
class MediaEvent:
    timestamp: datetime
    sender: str
    source: str
    source_line: int
    kind: str = "media"


@dataclass
class ParseResult:
    messages: list[Message]
    media_events: list[MediaEvent] | None = None
    system_events: int = 0
    preamble_lines: int = 0
    continuation_lines: int = 0

    def __post_init__(self) -> None:
        if self.media_events is None:
            self.media_events = []


@dataclass(frozen=True)
class Turn:
    sender: str
    text: str
    started_at: datetime
    ended_at: datetime
    source: str


def _parse_header(line: str) -> tuple[datetime, str] | None:
    clean_line = line.rstrip("\r\n")
    match = BRACKET_HEADER_RE.match(clean_line)
    if match:
        timestamp = datetime.strptime(
            f"{match.group('date')} {match.group('time')}", "%d.%m.%Y %H:%M:%S"
        )
        return timestamp, match.group("body")

    match = IOS_HEADER_RE.match(clean_line)
    if not match:
        return None
    raw_timestamp = f"{match.group('date')} {match.group('time')}"
    normalized = raw_timestamp.replace("\u00a0", " ").replace("\u202f", " ")
    normalized = re.sub(r"\s+", " ", normalized).strip()
    for timestamp_format in (
        "%m/%d/%y %I:%M %p",
        "%m/%d/%Y %I:%M %p",
        "%m/%d/%y %I:%M:%S %p",
        "%m/%d/%Y %I:%M:%S %p",
        "%m/%d/%y %H:%M",
        "%m/%d/%Y %H:%M",
        "%m/%d/%y %H:%M:%S",
        "%m/%d/%Y %H:%M:%S",
    ):
        try:
            return datetime.strptime(normalized, timestamp_format), match.group("body")
        except ValueError:
            continue
    return None


def clean_message_text(text: str) -> str:
    """Remove export control marks and media suffixes while preserving captions."""
    cleaned = text.replace("\u200e", "").replace("\u200f", "").strip()
    if MEDIA_ONLY_RE.fullmatch(cleaned) or CALL_EVENT_RE.fullmatch(cleaned):
        return ""
    cleaned = MEDIA_SUFFIX_RE.sub("", cleaned).rstrip()
    return cleaned


def has_omitted_media(text: str) -> bool:
    cleaned = text.replace("\u200e", "").replace("\u200f", "").strip()
    return bool(MEDIA_ONLY_RE.fullmatch(cleaned) or MEDIA_SUFFIX_RE.search(cleaned))


def is_call_event(text: str) -> bool:
    cleaned = text.replace("\u200e", "").replace("\u200f", "").strip()
    return bool(CALL_EVENT_RE.fullmatch(cleaned))


def parse_whatsapp_file(path: Path) -> ParseResult:
    result = ParseResult(messages=[])
    current_timestamp: datetime | None = None
    current_sender: str | None = None
    current_text: list[str] = []
    current_line = 0

    def flush() -> None:
        nonlocal current_timestamp, current_sender, current_text, current_line
        if current_timestamp is not None and current_sender is not None:
            raw_text = "\n".join(current_text)
            if has_omitted_media(raw_text) or is_call_event(raw_text):
                assert result.media_events is not None
                result.media_events.append(
                    MediaEvent(
                        timestamp=current_timestamp,
                        sender=current_sender,
                        source=path.name,
                        source_line=current_line,
                        kind="call" if is_call_event(raw_text) else "media",
                    )
                )
            text = clean_message_text(raw_text)
            if text:
                result.messages.append(
                    Message(
                        timestamp=current_timestamp,
                        sender=current_sender,
                        text=text,
                        source=path.name,
                        source_line=current_line,
                    )
                )
        current_timestamp = None
        current_sender = None
        current_text = []
        current_line = 0

    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            parsed = _parse_header(raw_line)
            if parsed is None:
                if current_timestamp is not None and current_sender is not None:
                    current_text.append(raw_line.rstrip("\r\n"))
                    result.continuation_lines += 1
                elif raw_line.strip():
                    result.preamble_lines += 1
                continue

            flush()
            timestamp, body = parsed
            sender, separator, text = body.partition(": ")
            if not separator or not sender.strip():
                result.system_events += 1
                continue
            current_timestamp = timestamp
            current_sender = sender.strip()
            current_text = [text]
            current_line = line_number

    flush()
    return result


def build_sessions(
    messages: list[Message], session_gap: timedelta
) -> list[list[Message]]:
    if not messages:
        return []
    ordered = sorted(messages, key=lambda message: message.timestamp)
    sessions: list[list[Message]] = [[ordered[0]]]
    for message in ordered[1:]:
        if message.timestamp - sessions[-1][-1].timestamp > session_gap:
            sessions.append([message])
        else:
            sessions[-1].append(message)
    return sessions


def messages_to_turns(messages: list[Message]) -> list[Turn]:
    turns: list[Turn] = []
    for message in messages:
        if turns and turns[-1].sender == message.sender:
            previous = turns[-1]
            turns[-1] = Turn(
                sender=previous.sender,
                text=f"{previous.text}\n{message.text}",
                started_at=previous.started_at,
                ended_at=message.timestamp,
                source=previous.source,
            )
        else:
            turns.append(
                Turn(
                    sender=message.sender,
                    text=message.text,
                    started_at=message.timestamp,
                    ended_at=message.timestamp,
                    source=message.source,
                )
            )
    return turns

