from __future__ import annotations

import base64
import binascii
import contextlib
import re
import sqlite3
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote


APPLE_EPOCH = datetime(2001, 1, 1, tzinfo=timezone.utc)
_BASE64_PAYLOAD_RE = re.compile(r"^[A-Za-z0-9+/]+={0,2}$")
DEFAULT_WHATSAPP_DB = (
    Path.home()
    / "Library"
    / "Group Containers"
    / "group.net.whatsapp.WhatsApp.shared"
    / "ChatStorage.sqlite"
)


@dataclass(frozen=True)
class ChatInfo:
    pk: int
    jid: str
    name: str
    is_group: bool
    last_message_at: str
    last_message_text: str
    message_count: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class LiveMessage:
    pk: int
    chat_pk: int
    chat_jid: str
    chat_name: str
    is_group: bool
    is_from_me: bool
    text: str
    timestamp: str
    message_type: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def apple_timestamp_to_local(value: float | int | None) -> datetime | None:
    if value is None:
        return None
    try:
        dt = APPLE_EPOCH + timedelta(seconds=float(value))
    except (OverflowError, ValueError, TypeError):
        return None
    return dt.astimezone()


@contextlib.contextmanager
def _connect_ro(db_path: Path) -> Iterator[sqlite3.Connection]:
    resolved = db_path.expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"WhatsApp database not found: {resolved}")
    uri = f"file:{quote(str(resolved))}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=2.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def is_encoded_payload(text: str | None) -> bool:
    """Return True for base64-encoded binary/protobuf payloads stored in ZTEXT (e.g. reactions)."""
    clean = (text or "").strip()
    if len(clean) < 40 or not _BASE64_PAYLOAD_RE.match(clean):
        return False
    padded = clean + "=" * (-len(clean) % 4)
    try:
        raw = base64.b64decode(padded, validate=True)
    except (binascii.Error, ValueError):
        return False
    if not raw:
        return False
    has_control = any(b < 0x20 and b not in (9, 10, 13) for b in raw)
    if has_control:
        return True
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        return True
    return False


def _message_display_text(text: str | None, message_type: int | None) -> str:
    clean = (text or "").strip()
    if clean:
        if is_encoded_payload(clean):
            return ""
        return clean
    if message_type in {1, 2, 3, 5, 7, 8, 11, 13, 15}:
        return "[media]"
    if message_type in {59, 60}:
        return "[call]"
    return ""


def _format_gap(delta: timedelta) -> str:
    hours = delta.total_seconds() / 3600.0
    if hours >= 48:
        days = int(round(hours / 24.0))
        return f"[{days} days later]"
    if hours >= 24:
        return "[1 day later]"
    return f"[{int(round(hours))} hours later]"


def list_chats(
    db_path: Path = DEFAULT_WHATSAPP_DB,
    *,
    include_groups: bool = False,
    limit: int = 200,
) -> list[ChatInfo]:
    """List recent WhatsApp chats from ChatStorage.sqlite in read-only mode."""
    session_filter = "ZSESSIONTYPE IN (0, 1)" if include_groups else "ZSESSIONTYPE = 0"
    query = f"""
        SELECT
            Z_PK,
            COALESCE(ZCONTACTJID, '') AS jid,
            COALESCE(ZPARTNERNAME, ZCONTACTJID, 'Unknown') AS name,
            COALESCE(ZSESSIONTYPE, 0) AS session_type,
            ZLASTMESSAGEDATE,
            COALESCE(ZLASTMESSAGETEXT, '') AS last_text,
            COALESCE(ZMESSAGECOUNTER, 0) AS msg_count
        FROM ZWACHATSESSION
        WHERE COALESCE(ZREMOVED, 0) = 0
          AND COALESCE(ZHIDDEN, 0) = 0
          AND {session_filter}
          AND ZCONTACTJID IS NOT NULL
          AND ZCONTACTJID != ''
          AND ZCONTACTJID NOT LIKE '%@status'
          AND ZCONTACTJID NOT LIKE '%@broadcast'
          AND ZCONTACTJID NOT LIKE '%@newsletter'
        ORDER BY COALESCE(ZLASTMESSAGEDATE, 0) DESC
        LIMIT ?
    """
    with _connect_ro(db_path) as conn:
        rows = conn.execute(query, (limit,)).fetchall()
    chats: list[ChatInfo] = []
    for row in rows:
        dt = apple_timestamp_to_local(row["ZLASTMESSAGEDATE"])
        last_text = str(row["last_text"]).strip()
        if is_encoded_payload(last_text):
            last_text = ""
        chats.append(
            ChatInfo(
                pk=int(row["Z_PK"]),
                jid=str(row["jid"]),
                name=str(row["name"]).strip() or str(row["jid"]),
                is_group=int(row["session_type"]) == 1,
                last_message_at=dt.isoformat(timespec="seconds") if dt else "",
                last_message_text=last_text,
                message_count=int(row["msg_count"]),
            )
        )
    return chats


def find_chat_by_jid(db_path: Path, jid: str) -> ChatInfo | None:
    query = """
        SELECT
            Z_PK,
            COALESCE(ZCONTACTJID, '') AS jid,
            COALESCE(ZPARTNERNAME, ZCONTACTJID, 'Unknown') AS name,
            COALESCE(ZSESSIONTYPE, 0) AS session_type,
            ZLASTMESSAGEDATE,
            COALESCE(ZLASTMESSAGETEXT, '') AS last_text,
            COALESCE(ZMESSAGECOUNTER, 0) AS msg_count
        FROM ZWACHATSESSION
        WHERE ZCONTACTJID = ?
        LIMIT 1
    """
    with _connect_ro(db_path) as conn:
        row = conn.execute(query, (jid,)).fetchone()
    if row is None:
        return None
    dt = apple_timestamp_to_local(row["ZLASTMESSAGEDATE"])
    last_text = str(row["last_text"]).strip()
    if is_encoded_payload(last_text):
        last_text = ""
    return ChatInfo(
        pk=int(row["Z_PK"]),
        jid=str(row["jid"]),
        name=str(row["name"]).strip() or str(row["jid"]),
        is_group=int(row["session_type"]) == 1,
        last_message_at=dt.isoformat(timespec="seconds") if dt else "",
        last_message_text=last_text,
        message_count=int(row["msg_count"]),
    )


def get_latest_message_pk(db_path: Path = DEFAULT_WHATSAPP_DB) -> int:
    with _connect_ro(db_path) as conn:
        row = conn.execute("SELECT COALESCE(MAX(Z_PK), 0) AS max_pk FROM ZWAMESSAGE").fetchone()
    return int(row["max_pk"]) if row else 0


def get_new_messages(
    db_path: Path,
    after_pk: int,
    *,
    limit: int = 200,
) -> list[LiveMessage]:
    query = """
        SELECT
            m.Z_PK AS pk,
            m.ZCHATSESSION AS chat_pk,
            COALESCE(c.ZCONTACTJID, '') AS chat_jid,
            COALESCE(c.ZPARTNERNAME, c.ZCONTACTJID, 'Unknown') AS chat_name,
            COALESCE(c.ZSESSIONTYPE, 0) AS session_type,
            COALESCE(m.ZISFROMME, 0) AS is_from_me,
            m.ZTEXT AS text,
            m.ZMESSAGEDATE AS msg_date,
            COALESCE(m.ZMESSAGETYPE, 0) AS msg_type
        FROM ZWAMESSAGE m
        JOIN ZWACHATSESSION c ON c.Z_PK = m.ZCHATSESSION
        WHERE m.Z_PK > ?
          AND COALESCE(c.ZSESSIONTYPE, 0) IN (0, 1)
          AND c.ZCONTACTJID IS NOT NULL
          AND c.ZCONTACTJID NOT LIKE '%@status'
          AND c.ZCONTACTJID NOT LIKE '%@broadcast'
          AND c.ZCONTACTJID NOT LIKE '%@newsletter'
        ORDER BY m.Z_PK ASC
        LIMIT ?
    """
    with _connect_ro(db_path) as conn:
        rows = conn.execute(query, (after_pk, limit)).fetchall()

    messages: list[LiveMessage] = []
    for row in rows:
        text = _message_display_text(row["text"], row["msg_type"])
        if not text:
            continue
        dt = apple_timestamp_to_local(row["msg_date"])
        messages.append(
            LiveMessage(
                pk=int(row["pk"]),
                chat_pk=int(row["chat_pk"]),
                chat_jid=str(row["chat_jid"]),
                chat_name=str(row["chat_name"]).strip() or str(row["chat_jid"]),
                is_group=int(row["session_type"]) == 1,
                is_from_me=bool(row["is_from_me"]),
                text=text,
                timestamp=dt.isoformat(timespec="seconds") if dt else "",
                message_type=int(row["msg_type"]),
            )
        )
    return messages


def get_recent_context(
    db_path: Path,
    chat_pk: int,
    *,
    max_turns: int = 14,
    max_raw_messages: int = 60,
    gap_hours: float = 6.0,
) -> tuple[list[dict[str, str]], int]:
    """Return recent merged turns for a chat with real ISO timestamps.

    Returns (context_messages, latest_pk). Each item is
    {"role": "user"|"assistant", "content": "...", "timestamp": "<iso>"}.
    """
    query = """
        SELECT
            Z_PK AS pk,
            COALESCE(ZISFROMME, 0) AS is_from_me,
            ZTEXT AS text,
            ZMESSAGEDATE AS msg_date,
            COALESCE(ZMESSAGETYPE, 0) AS msg_type
        FROM ZWAMESSAGE
        WHERE ZCHATSESSION = ?
        ORDER BY ZMESSAGEDATE DESC, Z_PK DESC
        LIMIT ?
    """
    with _connect_ro(db_path) as conn:
        rows = list(reversed(conn.execute(query, (chat_pk, max_raw_messages)).fetchall()))

    if not rows:
        return [], 0

    latest_pk = int(rows[-1]["pk"])
    burst_threshold = timedelta(minutes=5)

    turns: list[dict[str, object]] = []
    prev_dt: datetime | None = None

    for row in rows:
        text = _message_display_text(row["text"], row["msg_type"])
        if not text:
            continue
        role = "assistant" if bool(row["is_from_me"]) else "user"
        dt = apple_timestamp_to_local(row["msg_date"])
        ts_iso = dt.isoformat(timespec="seconds") if dt is not None else ""

        can_merge = (
            bool(turns)
            and turns[-1]["role"] == role
            and (
                prev_dt is None
                or dt is None
                or (dt - prev_dt) <= burst_threshold
            )
        )
        if can_merge:
            turns[-1]["content"] = f"{turns[-1]['content']}\n{text}"
        else:
            turns.append({"role": role, "content": text, "timestamp": ts_iso})
        if dt is not None:
            prev_dt = dt

    trimmed = turns[-max_turns:]
    return [
        {
            "role": str(item["role"]),
            "content": str(item["content"]),
            "timestamp": str(item["timestamp"]),
        }
        for item in trimmed
    ], latest_pk


def get_chat_history_examples(
    db_path: Path,
    chat_pk: int,
    *,
    chat_name: str = "",
    before_pk: int | None = None,
    max_raw_messages: int = 2500,
    context_turns: int = 6,
) -> list[dict[str, object]]:
    """Build retrieve()-compatible historical (context, response) examples directly from ChatStorage.sqlite."""
    if before_pk is not None and before_pk > 0:
        query = """
            SELECT
                Z_PK AS pk,
                COALESCE(ZISFROMME, 0) AS is_from_me,
                ZTEXT AS text,
                ZMESSAGEDATE AS msg_date,
                COALESCE(ZMESSAGETYPE, 0) AS msg_type
            FROM ZWAMESSAGE
            WHERE ZCHATSESSION = ? AND Z_PK < ?
            ORDER BY ZMESSAGEDATE DESC, Z_PK DESC
            LIMIT ?
        """
        params: tuple[object, ...] = (chat_pk, before_pk, max_raw_messages)
    else:
        query = """
            SELECT
                Z_PK AS pk,
                COALESCE(ZISFROMME, 0) AS is_from_me,
                ZTEXT AS text,
                ZMESSAGEDATE AS msg_date,
                COALESCE(ZMESSAGETYPE, 0) AS msg_type
            FROM ZWAMESSAGE
            WHERE ZCHATSESSION = ?
            ORDER BY ZMESSAGEDATE DESC, Z_PK DESC
            LIMIT ?
        """
        params = (chat_pk, max_raw_messages)

    with _connect_ro(db_path) as conn:
        rows = list(reversed(conn.execute(query, params).fetchall()))

    if not rows:
        return []

    burst_threshold = timedelta(minutes=5)
    turns: list[dict[str, object]] = []
    prev_dt: datetime | None = None

    for row in rows:
        text = _message_display_text(row["text"], row["msg_type"])
        if not text:
            continue
        role = "assistant" if bool(row["is_from_me"]) else "user"
        dt = apple_timestamp_to_local(row["msg_date"])
        ts_iso = dt.isoformat(timespec="seconds") if dt is not None else ""
        can_merge = (
            bool(turns)
            and turns[-1]["role"] == role
            and (prev_dt is None or dt is None or (dt - prev_dt) <= burst_threshold)
        )
        if can_merge:
            turns[-1]["content"] = f"{turns[-1]['content']}\n{text}"
        else:
            turns.append(
                {
                    "pk": int(row["pk"]),
                    "role": role,
                    "content": text,
                    "timestamp": ts_iso,
                }
            )
        if dt is not None:
            prev_dt = dt

    examples: list[dict[str, object]] = []
    for idx, turn in enumerate(turns):
        if turn["role"] != "assistant" or idx < 2:
            continue
        response = str(turn["content"]).strip()
        if not response or response in {"[media]", "[call]"}:
            continue
        preceding = turns[max(0, idx - context_turns) : idx]
        if not any(item["role"] == "user" for item in preceding):
            continue
        context = [
            {"role": str(item["role"]), "content": str(item["content"])}
            for item in preceding
        ]
        examples.append(
            {
                "id": f"wa_{chat_pk}_{turn['pk']}",
                "conversation": chat_name or str(chat_pk),
                "target_at": str(turn["timestamp"]),
                "context": context,
                "full_context": context,
                "response": response,
                "split": "train",
            }
        )
    return examples
