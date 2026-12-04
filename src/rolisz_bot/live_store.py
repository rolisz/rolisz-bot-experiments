from __future__ import annotations

import contextlib
import difflib
import json
import sqlite3
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path

from .whatsapp_db import is_encoded_payload


VALID_MODES = frozenset({"off", "local", "luna", "luna_shadow"})
VALID_PROFILE_SOURCES = frozenset({"local", "luna"})
VALID_FEEDBACK = frozenset({"", "good", "bad", "off_screen", "dismissed"})
PLACEHOLDER_TEXTS = frozenset({"[media]", "[call]", "[image]", "[video]", "[audio]", "[sticker]"})


def _is_placeholder_only(text: str | None) -> bool:
    lines = [line.strip().casefold() for line in (text or "").splitlines() if line.strip()]
    return bool(lines) and all(line in PLACEHOLDER_TEXTS for line in lines)


def _has_corrupted_unicode(text: str | None) -> bool:
    for ch in text or "":
        code = ord(ch)
        # Planes 4-13 (unassigned) and Planes 15-16 (supplementary private-use).
        if (0x40000 <= code <= 0xDFFFF) or code >= 0xF0000:
            return True
    return False


def dpo_noise_reason(row: sqlite3.Row | dict[str, object]) -> str | None:
    """Return a short reason string if a paired draft row is too noisy for DPO, else None."""
    draft_text = str(row["draft_text"] or "").strip()
    sent_text = str(row["sent_text"] or "").strip()
    trigger_text = str(row["trigger_text"] or "").strip()
    if not draft_text:
        return "empty_draft"
    if not sent_text:
        return "empty_sent"
    if _is_placeholder_only(trigger_text):
        return "media_trigger"
    if _is_placeholder_only(sent_text):
        return "media_sent"
    if is_encoded_payload(trigger_text) or is_encoded_payload(sent_text):
        return "encoded_payload"
    if _has_corrupted_unicode(draft_text) or _has_corrupted_unicode(sent_text):
        return "corrupted_unicode"
    return None


def _parse_iso(value: str | None) -> datetime | None:
    raw = (value or "").strip()
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw)
    except ValueError:
        return None


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def text_similarity(first: str, second: str) -> float:
    a = " ".join(first.split()).casefold()
    b = " ".join(second.split()).casefold()
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    char_ratio = difflib.SequenceMatcher(None, a, b).ratio()
    a_words = set(a.split())
    b_words = set(b.split())
    word_ratio = len(a_words & b_words) / max(1, len(a_words | b_words))
    return 0.5 * char_ratio + 0.5 * word_ratio


def classify_outcome(draft_text: str, sent_text: str) -> tuple[str, float]:
    sim = text_similarity(draft_text, sent_text)
    if sim >= 0.90:
        return "accepted", round(sim, 4)
    if sim >= 0.35:
        return "edited", round(sim, 4)
    return "ignored", round(sim, 4)


class LiveStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS contact_policies (
                    jid TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    is_group INTEGER NOT NULL DEFAULT 0,
                    mode TEXT NOT NULL DEFAULT 'off',
                    notify INTEGER NOT NULL DEFAULT 1,
                    style_note TEXT NOT NULL DEFAULT '',
                    profile_text TEXT NOT NULL DEFAULT '',
                    profile_updated_at TEXT NOT NULL DEFAULT '',
                    profile_last_pk INTEGER NOT NULL DEFAULT 0,
                    profile_source TEXT NOT NULL DEFAULT 'local',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS drafts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_jid TEXT NOT NULL,
                    chat_name TEXT NOT NULL,
                    trigger_pk INTEGER NOT NULL,
                    trigger_text TEXT NOT NULL,
                    context_json TEXT NOT NULL,
                    source TEXT NOT NULL,
                    model TEXT NOT NULL,
                    is_shadow INTEGER NOT NULL DEFAULT 0,
                    draft_text TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    sent_pk INTEGER,
                    sent_text TEXT,
                    sent_at TEXT,
                    outcome TEXT,
                    similarity REAL,
                    user_feedback TEXT NOT NULL DEFAULT '',
                    prompt_json TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_drafts_chat_status
                    ON drafts (chat_jid, status, created_at);
                """
            )
            cols = {
                str(row["name"])
                for row in conn.execute("PRAGMA table_info(drafts)").fetchall()
            }
            if "prompt_json" not in cols:
                conn.execute("ALTER TABLE drafts ADD COLUMN prompt_json TEXT NOT NULL DEFAULT ''")

            pcols = {
                str(row["name"])
                for row in conn.execute("PRAGMA table_info(contact_policies)").fetchall()
            }
            if "profile_text" not in pcols:
                conn.execute("ALTER TABLE contact_policies ADD COLUMN profile_text TEXT NOT NULL DEFAULT ''")
            if "profile_updated_at" not in pcols:
                conn.execute("ALTER TABLE contact_policies ADD COLUMN profile_updated_at TEXT NOT NULL DEFAULT ''")
            if "profile_last_pk" not in pcols:
                conn.execute("ALTER TABLE contact_policies ADD COLUMN profile_last_pk INTEGER NOT NULL DEFAULT 0")
            if "profile_source" not in pcols:
                conn.execute("ALTER TABLE contact_policies ADD COLUMN profile_source TEXT NOT NULL DEFAULT 'local'")

    def get_policy(self, jid: str) -> dict[str, object]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM contact_policies WHERE jid = ?", (jid,)
            ).fetchone()
        if row is None:
            return {
                "jid": jid,
                "name": jid,
                "isGroup": False,
                "mode": "off",
                "notify": True,
                "styleNote": "",
                "profileText": "",
                "profileUpdatedAt": "",
                "profileLastPk": 0,
                "profileSource": "local",
                "updatedAt": "",
            }
        return self._row_to_policy(row)

    def list_policies(self) -> dict[str, dict[str, object]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM contact_policies").fetchall()
        return {str(row["jid"]): self._row_to_policy(row) for row in rows}

    def upsert_policy(
        self,
        jid: str,
        *,
        name: str,
        is_group: bool = False,
        mode: str = "off",
        notify: bool = True,
        style_note: str = "",
    ) -> dict[str, object]:
        if mode not in VALID_MODES:
            raise ValueError(f"Invalid mode: {mode!r}. Expected one of {sorted(VALID_MODES)}.")
        now = _now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO contact_policies (jid, name, is_group, mode, notify, style_note, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(jid) DO UPDATE SET
                    name = excluded.name,
                    is_group = excluded.is_group,
                    mode = excluded.mode,
                    notify = excluded.notify,
                    style_note = excluded.style_note,
                    updated_at = excluded.updated_at
                """,
                (jid, name, int(is_group), mode, int(notify), style_note.strip(), now),
            )
        return self.get_policy(jid)

    def update_profile(
        self,
        jid: str,
        *,
        name: str,
        profile_text: str | None = None,
        last_pk: int | None = None,
        profile_source: str | None = None,
        is_group: bool = False,
    ) -> dict[str, object]:
        if profile_source is not None and profile_source not in VALID_PROFILE_SOURCES:
            raise ValueError(f"Invalid profile_source: {profile_source!r}.")
        now = _now_iso()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT jid, profile_text, profile_updated_at, profile_last_pk, profile_source FROM contact_policies WHERE jid = ?",
                (jid,),
            ).fetchone()
            resolved_text = (
                profile_text.strip()
                if profile_text is not None
                else (str(existing["profile_text"]) if existing is not None else "")
            )
            resolved_pk = (
                int(last_pk)
                if last_pk is not None
                else (int(existing["profile_last_pk"]) if existing is not None else 0)
            )
            resolved_source = (
                profile_source
                if profile_source is not None
                else (str(existing["profile_source"]) if existing is not None else "local")
            )
            resolved_updated = (
                now
                if profile_text is not None
                else (str(existing["profile_updated_at"]) if existing is not None else "")
            )
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO contact_policies (
                        jid, name, is_group, mode, notify, style_note,
                        profile_text, profile_updated_at, profile_last_pk, profile_source, updated_at
                    )
                    VALUES (?, ?, ?, 'off', 1, '', ?, ?, ?, ?, ?)
                    """,
                    (jid, name, int(is_group), resolved_text, resolved_updated, resolved_pk, resolved_source, now),
                )
            else:
                conn.execute(
                    """
                    UPDATE contact_policies
                    SET profile_text = ?, profile_updated_at = ?, profile_last_pk = ?, profile_source = ?, updated_at = ?
                    WHERE jid = ?
                    """,
                    (resolved_text, resolved_updated, resolved_pk, resolved_source, now, jid),
                )
        return self.get_policy(jid)

    def create_draft(
        self,
        *,
        chat_jid: str,
        chat_name: str,
        trigger_pk: int,
        trigger_text: str,
        context: list[dict[str, str]],
        source: str,
        model: str,
        draft_text: str,
        is_shadow: bool = False,
        prompt_payload: dict[str, object] | None = None,
    ) -> dict[str, object]:
        now = _now_iso()
        prompt_serialized = (
            json.dumps(prompt_payload, ensure_ascii=False) if prompt_payload is not None else ""
        )
        with self._connect() as conn:
            # Mark older pending drafts of the same source for this chat as superseded.
            conn.execute(
                """
                UPDATE drafts
                SET status = 'superseded'
                WHERE chat_jid = ? AND source = ? AND is_shadow = ? AND status = 'pending'
                """,
                (chat_jid, source, int(is_shadow)),
            )
            cursor = conn.execute(
                """
                INSERT INTO drafts (
                    chat_jid, chat_name, trigger_pk, trigger_text, context_json,
                    source, model, is_shadow, draft_text, status, prompt_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)
                """,
                (
                    chat_jid,
                    chat_name,
                    trigger_pk,
                    trigger_text,
                    json.dumps(context, ensure_ascii=False),
                    source,
                    model,
                    int(is_shadow),
                    draft_text,
                    prompt_serialized,
                    now,
                ),
            )
            draft_id = int(cursor.lastrowid or 0)
            row = conn.execute("SELECT * FROM drafts WHERE id = ?", (draft_id,)).fetchone()
        assert row is not None
        return self._row_to_draft(row)

    def get_draft(self, draft_id: int) -> dict[str, object] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM drafts WHERE id = ?", (draft_id,)).fetchone()
        return self._row_to_draft(row) if row is not None else None

    def list_drafts(
        self,
        *,
        limit: int = 50,
        include_shadow: bool = False,
        status: str | None = None,
    ) -> list[dict[str, object]]:
        clauses: list[str] = []
        params: list[object] = []
        if not include_shadow:
            clauses.append("is_shadow = 0")
        if status:
            clauses.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM drafts {where} ORDER BY id DESC LIMIT ?",
                params,
            ).fetchall()
        return [self._row_to_draft(row) for row in rows]

    def resolve_drafts_for_sent_message(
        self,
        *,
        chat_jid: str,
        sent_pk: int,
        sent_text: str,
        sent_at: str,
        max_age_minutes: int = 120,
        coalesce_window_seconds: float = 90.0,
        min_coalesce_sent_pk: int = 0,
    ) -> list[dict[str, object]]:
        """Pair pending drafts for chat_jid with the message Roland actually sent.

        If no pending drafts exist, consecutive outgoing bubbles within
        ``coalesce_window_seconds`` (with no intervening incoming message) are
        appended to the most recently resolved draft(s) for ``chat_jid`` and
        their outcome/similarity are recomputed.
        """
        cutoff = (datetime.now().astimezone() - timedelta(minutes=max_age_minutes)).isoformat(
            timespec="seconds"
        )
        updated: list[dict[str, object]] = []
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM drafts
                WHERE chat_jid = ? AND status = 'pending' AND created_at >= ?
                ORDER BY id ASC
                """,
                (chat_jid, cutoff),
            ).fetchall()
            if rows:
                for row in rows:
                    outcome, similarity = classify_outcome(str(row["draft_text"]), sent_text)
                    conn.execute(
                        """
                        UPDATE drafts
                        SET status = 'sent',
                            sent_pk = ?,
                            sent_text = ?,
                            sent_at = ?,
                            outcome = ?,
                            similarity = ?
                        WHERE id = ?
                        """,
                        (sent_pk, sent_text, sent_at, outcome, similarity, int(row["id"])),
                    )
                    refreshed = conn.execute(
                        "SELECT * FROM drafts WHERE id = ?", (int(row["id"]),)
                    ).fetchone()
                    if refreshed is not None:
                        updated.append(self._row_to_draft(refreshed))
                return updated

            clean_next = sent_text.strip()
            new_dt = _parse_iso(sent_at)
            if coalesce_window_seconds <= 0 or not clean_next or new_dt is None:
                return updated

            latest_row = conn.execute(
                """
                SELECT MAX(sent_pk) AS max_sent_pk
                FROM drafts
                WHERE chat_jid = ? AND status = 'sent' AND sent_pk IS NOT NULL
                """,
                (chat_jid,),
            ).fetchone()
            prev_sent_pk = int(latest_row["max_sent_pk"]) if latest_row and latest_row["max_sent_pk"] else 0
            if prev_sent_pk <= 0 or sent_pk <= prev_sent_pk or prev_sent_pk <= min_coalesce_sent_pk:
                return updated

            # Do not coalesce across a newer incoming trigger that already created a draft.
            newer_trigger = conn.execute(
                "SELECT 1 FROM drafts WHERE chat_jid = ? AND trigger_pk > ? LIMIT 1",
                (chat_jid, prev_sent_pk),
            ).fetchone()
            if newer_trigger is not None:
                return updated

            recent_rows = conn.execute(
                """
                SELECT * FROM drafts
                WHERE chat_jid = ? AND status = 'sent' AND sent_pk = ?
                ORDER BY id ASC
                """,
                (chat_jid, prev_sent_pk),
            ).fetchall()
            for row in recent_rows:
                prev_dt = _parse_iso(str(row["sent_at"] or ""))
                if prev_dt is None:
                    continue
                delta_seconds = (new_dt - prev_dt).total_seconds()
                if delta_seconds < -5.0 or delta_seconds > coalesce_window_seconds:
                    continue
                prev_text = str(row["sent_text"] or "").rstrip()
                merged_text = f"{prev_text}\n{clean_next}" if prev_text else clean_next
                outcome, similarity = classify_outcome(str(row["draft_text"]), merged_text)
                conn.execute(
                    """
                    UPDATE drafts
                    SET sent_pk = ?,
                        sent_text = ?,
                        sent_at = ?,
                        outcome = ?,
                        similarity = ?
                    WHERE id = ?
                    """,
                    (sent_pk, merged_text, sent_at, outcome, similarity, int(row["id"])),
                )
                refreshed = conn.execute(
                    "SELECT * FROM drafts WHERE id = ?", (int(row["id"]),)
                ).fetchone()
                if refreshed is not None:
                    updated.append(self._row_to_draft(refreshed))
        return updated

    def set_draft_feedback(self, draft_id: int, feedback: str) -> dict[str, object]:
        if feedback not in VALID_FEEDBACK:
            raise ValueError(f"Invalid feedback: {feedback!r}.")
        with self._connect() as conn:
            if feedback == "dismissed":
                conn.execute(
                    "UPDATE drafts SET status = 'dismissed', user_feedback = 'dismissed' WHERE id = ?",
                    (draft_id,),
                )
            else:
                conn.execute(
                    "UPDATE drafts SET user_feedback = ? WHERE id = ?",
                    (feedback, draft_id),
                )
            row = conn.execute("SELECT * FROM drafts WHERE id = ?", (draft_id,)).fetchone()
        if row is None:
            raise KeyError(f"Draft {draft_id} not found.")
        return self._row_to_draft(row)

    def rlhf_stats(self) -> dict[str, object]:
        with self._connect() as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM drafts").fetchone()[0])
            pending = int(
                conn.execute("SELECT COUNT(*) FROM drafts WHERE status = 'pending' AND is_shadow = 0").fetchone()[0]
            )
            by_outcome = {
                str(row[0]): int(row[1])
                for row in conn.execute(
                    """
                    SELECT COALESCE(outcome, 'pending'), COUNT(*)
                    FROM drafts
                    WHERE status = 'sent' AND user_feedback != 'off_screen'
                    GROUP BY outcome
                    """
                ).fetchall()
            }
            dpo_candidates = conn.execute(
                """
                SELECT draft_text, sent_text, trigger_text FROM drafts
                WHERE status = 'sent'
                  AND outcome IN ('edited', 'ignored')
                  AND user_feedback != 'off_screen'
                  AND sent_text IS NOT NULL
                  AND TRIM(sent_text) != ''
                """
            ).fetchall()
            dpo_ready = sum(1 for row in dpo_candidates if dpo_noise_reason(row) is None)
            dpo_filtered = len(dpo_candidates) - dpo_ready
            off_screen = int(
                conn.execute(
                    "SELECT COUNT(*) FROM drafts WHERE user_feedback = 'off_screen'"
                ).fetchone()[0]
            )
            enabled_contacts = int(
                conn.execute(
                    "SELECT COUNT(*) FROM contact_policies WHERE mode != 'off'"
                ).fetchone()[0]
            )
        return {
            "totalDrafts": total,
            "pendingDrafts": pending,
            "enabledContacts": enabled_contacts,
            "accepted": by_outcome.get("accepted", 0),
            "edited": by_outcome.get("edited", 0),
            "ignored": by_outcome.get("ignored", 0),
            "offScreen": off_screen,
            "dpoReady": dpo_ready,
            "dpoFilteredOut": dpo_filtered,
        }

    def export_dpo_pairs(
        self, *, source: str | None = None, include_noisy: bool = False
    ) -> list[dict[str, object]]:
        clauses = [
            "status = 'sent'",
            "outcome IN ('edited', 'ignored')",
            "user_feedback != 'off_screen'",
            "sent_text IS NOT NULL",
            "TRIM(sent_text) != ''",
        ]
        params: list[object] = []
        if source:
            clauses.append("source = ?")
            params.append(source)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM drafts WHERE {' AND '.join(clauses)} ORDER BY id ASC",
                params,
            ).fetchall()
        pairs: list[dict[str, object]] = []
        for row in rows:
            if not include_noisy and dpo_noise_reason(row) is not None:
                continue
            pairs.append(
                {
                    "id": int(row["id"]),
                    "chat_jid": str(row["chat_jid"]),
                    "chat_name": str(row["chat_name"]),
                    "source": str(row["source"]),
                    "model": str(row["model"]),
                    "is_shadow": bool(row["is_shadow"]),
                    "context": json.loads(str(row["context_json"])),
                    "chosen": str(row["sent_text"]),
                    "rejected": str(row["draft_text"]),
                    "outcome": str(row["outcome"]),
                    "similarity": row["similarity"],
                    "created_at": str(row["created_at"]),
                    "sent_at": str(row["sent_at"] or ""),
                }
            )
        return pairs

    @staticmethod
    def _row_to_policy(row: sqlite3.Row) -> dict[str, object]:
        keys = row.keys()
        return {
            "jid": str(row["jid"]),
            "name": str(row["name"]),
            "isGroup": bool(row["is_group"]),
            "mode": str(row["mode"]),
            "notify": bool(row["notify"]),
            "styleNote": str(row["style_note"]),
            "profileText": str(row["profile_text"]) if "profile_text" in keys else "",
            "profileUpdatedAt": str(row["profile_updated_at"]) if "profile_updated_at" in keys else "",
            "profileLastPk": int(row["profile_last_pk"]) if "profile_last_pk" in keys else 0,
            "profileSource": str(row["profile_source"]) if "profile_source" in keys else "local",
            "updatedAt": str(row["updated_at"]),
        }

    @staticmethod
    def _row_to_draft(row: sqlite3.Row) -> dict[str, object]:
        raw_prompt = str(row["prompt_json"]) if "prompt_json" in row.keys() and row["prompt_json"] else ""
        prompt_obj = json.loads(raw_prompt) if raw_prompt else None
        return {
            "id": int(row["id"]),
            "chatJid": str(row["chat_jid"]),
            "chatName": str(row["chat_name"]),
            "triggerPk": int(row["trigger_pk"]),
            "triggerText": str(row["trigger_text"]),
            "context": json.loads(str(row["context_json"])),
            "prompt": prompt_obj,
            "source": str(row["source"]),
            "model": str(row["model"]),
            "isShadow": bool(row["is_shadow"]),
            "draftText": str(row["draft_text"]),
            "status": str(row["status"]),
            "sentPk": row["sent_pk"],
            "sentText": row["sent_text"],
            "sentAt": row["sent_at"],
            "outcome": row["outcome"],
            "similarity": row["similarity"],
            "userFeedback": str(row["user_feedback"]),
            "createdAt": str(row["created_at"]),
        }
