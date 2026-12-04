from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from .dataset import conversation_name
from .retrieval import conversation_label
from .whatsapp import parse_whatsapp_file


MAX_MESSAGE_CHARS = 300
MEDIA_PLACEHOLDER = "[media or call]"


@dataclass(frozen=True)
class TimelineMessage:
    timestamp: datetime
    conversation: str
    is_self: bool
    sender: str
    text: str


class LifeTimeline:
    """Every chat's messages in time order, for leakage-safe lookups before a reply."""

    def __init__(self, messages: list[TimelineMessage]) -> None:
        self.messages = sorted(messages, key=lambda item: item.timestamp)
        self._timestamps = [item.timestamp for item in self.messages]

    @classmethod
    def from_exports(cls, input_paths: list[Path], self_name: str) -> LifeTimeline:
        messages: list[TimelineMessage] = []
        for path in input_paths:
            conversation = conversation_name(path)
            parsed = parse_whatsapp_file(path)
            messages.extend(
                TimelineMessage(
                    timestamp=message.timestamp,
                    conversation=conversation,
                    is_self=message.sender == self_name,
                    sender=message.sender,
                    text=message.text,
                )
                for message in parsed.messages
            )
            messages.extend(
                TimelineMessage(
                    timestamp=event.timestamp,
                    conversation=conversation,
                    is_self=event.sender == self_name,
                    sender=event.sender,
                    text=MEDIA_PLACEHOLDER,
                )
                for event in parsed.media_events or []
            )
        return cls(messages)

    def between(self, start: datetime, end: datetime) -> list[TimelineMessage]:
        """Messages with start <= timestamp < end."""
        low = bisect_left(self._timestamps, start)
        high = bisect_left(self._timestamps, end)
        return self.messages[low:high]


def _clip(text: str) -> str:
    flat = " / ".join(line.strip() for line in text.splitlines() if line.strip())
    if len(flat) <= MAX_MESSAGE_CHARS:
        return flat
    return flat[: MAX_MESSAGE_CHARS - 1].rstrip() + "…"


def select_life_messages(
    timeline: LifeTimeline,
    conversation: str,
    target_at: datetime,
    session_started_at: datetime,
    window_hours: float = 72,
    max_messages: int = 300,
    max_chars: int = 24_000,
) -> list[TimelineMessage]:
    """Pick the most recent background messages Roland could have seen before replying.

    WhatsApp timestamps have minute resolution, so anything in the reply's own minute
    is excluded. The current chat contributes only messages from before the session
    being answered; the visible transcript already covers the session itself.
    """
    candidates = [
        message
        for message in timeline.between(target_at - timedelta(hours=window_hours), target_at)
        if message.conversation != conversation or message.timestamp < session_started_at
    ]
    selected: list[TimelineMessage] = []
    used_chars = 0
    for message in reversed(candidates[-max_messages:]):
        cost = len(_clip(message.text)) + 40
        if used_chars + cost > max_chars:
            break
        selected.append(message)
        used_chars += cost
    selected.reverse()
    return selected


def format_life_context(
    messages: list[TimelineMessage],
    conversation: str,
    target_at: datetime,
    window_hours: float = 72,
) -> str:
    by_chat: dict[str, list[TimelineMessage]] = {}
    for message in messages:
        by_chat.setdefault(message.conversation, []).append(message)
    # Most recently active chats go last, closest to the live conversation.
    ordered_chats = sorted(by_chat, key=lambda chat: by_chat[chat][-1].timestamp)

    sections: list[str] = []
    for chat in ordered_chats:
        other_person = conversation_label(chat)
        heading = (
            f"## Earlier in this same chat with {other_person}, before the current session"
            if chat == conversation
            else f"## Chat with {other_person}"
        )
        lines = [heading]
        for message in by_chat[chat]:
            speaker = "Roland (you)" if message.is_self else other_person
            stamp = message.timestamp.strftime("%a %Y-%m-%d %H:%M")
            lines.append(f"[{stamp}] {speaker}: {_clip(message.text)}")
        sections.append("\n".join(lines))

    body = "\n\n".join(sections) if sections else "(no messages in other chats in this window)"
    return (
        "### BACKGROUND — WHAT WAS GOING ON IN ROLAND'S LIFE (NOT THE CONVERSATION TO ANSWER)\n"
        f"<current_time>{target_at.strftime('%A %Y-%m-%d %H:%M')}</current_time>\n"
        "<recent_life_context>\n"
        f"Messages from Roland's other WhatsApp chats in the {window_hours:g} hours before "
        "this reply, oldest first. Roland knows all of this. Use it only where it would "
        "naturally inform his reply; never mention that you were given it.\n\n"
        f"{body}\n"
        "</recent_life_context>"
    )


def build_life_context(
    timeline: LifeTimeline,
    conversation: str,
    target_at: datetime,
    session_started_at: datetime,
    window_hours: float = 72,
    max_messages: int = 300,
    max_chars: int = 24_000,
) -> tuple[str, int]:
    messages = select_life_messages(
        timeline,
        conversation,
        target_at,
        session_started_at,
        window_hours=window_hours,
        max_messages=max_messages,
        max_chars=max_chars,
    )
    return format_life_context(messages, conversation, target_at, window_hours), len(messages)
