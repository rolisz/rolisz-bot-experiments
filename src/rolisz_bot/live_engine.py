from __future__ import annotations

import json
import logging
import os
import queue
import re
import subprocess
import threading
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from openai import OpenAI

from .checkpoint_review import clean_generated_reply
from .dataset import SYSTEM_PROMPT
from .live_store import LiveStore
from .retrieval import (
    MIN_HISTORICAL_CONTEXT_MESSAGES,
    Match,
    context_items,
    format_transcript,
    load_training_records,
    retrieve,
)
from .whatsapp_db import (
    DEFAULT_WHATSAPP_DB,
    LiveMessage,
    find_chat_by_jid,
    get_chat_history_examples,
    get_latest_message_pk,
    get_new_messages,
    get_recent_context,
)


LOGGER = logging.getLogger(__name__)
NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def _normalize_name(value: str) -> str:
    return NON_ALNUM_RE.sub("", value.casefold())


def _escape_applescript(text: str) -> str:
    single_line = " ".join(text.splitlines()).strip()
    return single_line.replace("\\", "\\\\").replace('"', '\\"')


def send_macos_notification(title: str, subtitle: str, body: str) -> bool:
    """Fire a native macOS Notification Center banner via osascript."""
    preview = body if len(body) <= 180 else body[:177].rstrip() + "..."
    script = (
        f'display notification "{_escape_applescript(preview)}" '
        f'with title "{_escape_applescript(title)}" '
        f'subtitle "{_escape_applescript(subtitle)}" '
        f'sound name "Glass"'
    )
    try:
        subprocess.run(
            ["osascript", "-e", script],
            check=False,
            capture_output=True,
            timeout=5.0,
        )
        return True
    except Exception:
        LOGGER.warning("macOS notification failed", exc_info=True)
        return False


def copy_to_clipboard(text: str, *, open_whatsapp: bool = False) -> None:
    subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=True, timeout=5.0)
    if open_whatsapp:
        subprocess.run(["open", "-a", "WhatsApp"], check=False, timeout=5.0)


def _capped_historical_transcript(
    record: dict[str, object],
    other_person: str,
    *,
    max_turns: int = 6,
    max_chars: int = 1200,
) -> str:
    items = [
        *context_items(record, max_messages=max_turns),
        {"role": "assistant", "content": str(record.get("response", ""))},
    ]
    transcript = format_transcript(items, other_person)
    if len(transcript) > max_chars:
        transcript = transcript[-max_chars:].lstrip()
    return transcript


def format_dated_transcript(
    items: list[dict[str, str]],
    other_person: str,
    *,
    gap_hours: float = 2.0,
) -> str:
    """Format a live transcript with standalone date/time headers between sessions."""
    lines: list[str] = []
    prev_dt: datetime | None = None
    gap_threshold = timedelta(hours=gap_hours)

    for item in items:
        content = str(item.get("content", "")).strip()
        if not content:
            continue
        ts_raw = str(item.get("timestamp", "")).strip()
        dt: datetime | None = None
        if ts_raw:
            try:
                dt = datetime.fromisoformat(ts_raw)
            except ValueError:
                dt = None

        if dt is not None:
            need_header = (
                prev_dt is None
                or dt.date() != prev_dt.date()
                or (dt - prev_dt) >= gap_threshold
            )
            if need_header:
                if lines:
                    lines.append("")
                lines.append(f"--- {dt:%a, %d %b %Y · %H:%M} ---")
            prev_dt = dt

        speaker = (
            "Roland (you)"
            if item.get("role") == "assistant"
            else f"{other_person} (other person)"
        )
        lines.append(f"{speaker}: {content}")
    return "\n".join(lines)


PROFILE_SYSTEM_PROMPT = (
    "You maintain a concise, factual rolling memory profile for a WhatsApp contact so multi-day "
    "conversations with Roland Szabo flow naturally. Keep it under 220 words with short bullets:\n"
    "1. Who they are & recurring references: relationship to Roland, key people/places/nicknames "
    "that come up often.\n"
    "2. Active projects, tasks & open loops: things Roland and this person are currently working on, "
    "deciding, waiting on, or promised to follow up on (include dates when known; drop resolved items).\n"
    "3. Important events & plans: upcoming trips, meetings, appointments, or notable recent life events "
    "(with dates).\n"
    "4. Brief communication note (1 line max): primary language(s) and register.\n"
    "Stick strictly to evidence in the transcript and existing profile. Do not invent facts."
)


def build_live_prompt(
    *,
    chat_name: str,
    context: list[dict[str, str]],
    matches: list[Match],
    style_note: str = "",
    profile_text: str = "",
) -> tuple[str, list[dict[str, str]]]:
    """Build (system_prompt, user_messages) with capped few-shots for fast live drafting."""
    instructions = SYSTEM_PROMPT
    if profile_text.strip():
        instructions = f"{instructions}\n\nContact profile for {chat_name}:\n{profile_text.strip()}"
    if style_note.strip():
        instructions = f"{instructions}\n\nAdditional style note for {chat_name}: {style_note.strip()}"

    messages: list[dict[str, str]] = []
    total = len(matches)
    for index, match in enumerate(reversed(matches), start=1):
        transcript = _capped_historical_transcript(match.record, chat_name)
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

    now_label = datetime.now().astimezone().strftime("%a, %d %b %Y · %H:%M")
    live_transcript = format_dated_transcript(context, chat_name)
    messages.append(
        {
            "role": "user",
            "content": (
                "### CURRENT CONVERSATION — REPLY TO THIS ONLY\n"
                f"Current time: {now_label}\n"
                "This is the live conversation. Write Roland's next reply to it; do not "
                "continue any historical example.\n\n"
                "<current_transcript>\n"
                f"{live_transcript}\n"
                "</current_transcript>\n\n"
                "Write only Roland's next WhatsApp message or short message burst."
            ),
        }
    )
    return instructions, messages


class EventBus:
    """Thread-safe pub/sub fan-out for Server-Sent Events."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: set[queue.Queue[dict[str, object]]] = set()

    def subscribe(self) -> queue.Queue[dict[str, object]]:
        subscriber: queue.Queue[dict[str, object]] = queue.Queue(maxsize=100)
        with self._lock:
            self._subscribers.add(subscriber)
        return subscriber

    def unsubscribe(self, subscriber: queue.Queue[dict[str, object]]) -> None:
        with self._lock:
            self._subscribers.discard(subscriber)

    def publish(self, event_type: str, payload: dict[str, object]) -> None:
        event = {"type": event_type, "data": payload}
        with self._lock:
            subscribers = list(self._subscribers)
        for subscriber in subscribers:
            try:
                subscriber.put_nowait(event)
            except queue.Full:
                pass


class LiveDraftGenerator:
    def __init__(
        self,
        *,
        whatsapp_db: Path | None = None,
        examples_path: Path | None = None,
        luna_model: str = "gpt-6-luna",
        reasoning_effort: str = "low",
        retrieval_examples: int = 5,
        local_model_path: str = "models/Qwen3.8-27B-4bit",
        local_adapter_path: str | None = None,
        local_temperature: float = 0.7,
    ) -> None:
        self.whatsapp_db = whatsapp_db
        self.luna_model = luna_model
        self.reasoning_effort = reasoning_effort
        self.retrieval_examples = retrieval_examples
        self.local_model_path = local_model_path
        self.local_adapter_path = local_adapter_path
        self.local_temperature = local_temperature

        self._by_conversation: dict[str, list[dict[str, object]]] = defaultdict(list)
        if examples_path is not None and examples_path.exists():
            for record in load_training_records(examples_path):
                if len(context_items(record)) >= MIN_HISTORICAL_CONTEXT_MESSAGES:
                    key = _normalize_name(str(record.get("conversation", "")))
                    if key:
                        self._by_conversation[key].append(record)

        self._local_lock = threading.Lock()
        self._mlx_model: Any = None
        self._mlx_tokenizer: Any = None

    def _find_historical_records(self, chat_name: str) -> list[dict[str, object]]:
        norm = _normalize_name(chat_name)
        if not norm:
            return []
        if norm in self._by_conversation:
            return self._by_conversation[norm]
        for key, records in self._by_conversation.items():
            if norm in key or key in norm:
                return records
        return []

    def _retrieve_matches(
        self,
        chat_name: str,
        context: list[dict[str, str]],
        *,
        chat_pk: int | None = None,
        before_pk: int | None = None,
    ) -> list[Match]:
        if self.retrieval_examples <= 0:
            return []
        pool: list[dict[str, object]] = []
        if self.whatsapp_db is not None and chat_pk is not None:
            try:
                # Exclude the latest ~60 messages already in the live context window.
                cutoff_pk = max(1, before_pk - 60) if before_pk else None
                pool = get_chat_history_examples(
                    self.whatsapp_db,
                    chat_pk,
                    chat_name=chat_name,
                    before_pk=cutoff_pk,
                )
            except Exception:
                LOGGER.warning("Live DB few-shot lookup failed for %s", chat_name, exc_info=True)
        if not pool:
            pool = self._find_historical_records(chat_name)
        if not pool:
            return []

        query = "\n".join(item["content"] for item in context[-6:])
        matches = retrieve(pool, query, self.retrieval_examples)

        # If lexical overlap returned fewer than requested (e.g. short incoming message),
        # top up with the most recent substantive replies from the same chat.
        if len(matches) < self.retrieval_examples:
            seen_ids = {str(m.record.get("id", "")) for m in matches}
            recent_substantive = [
                rec
                for rec in reversed(pool)
                if str(rec.get("id", "")) not in seen_ids and len(str(rec.get("response", ""))) >= 12
            ]
            fallback_pool = recent_substantive or [
                rec for rec in reversed(pool) if str(rec.get("id", "")) not in seen_ids
            ]
            for rec in fallback_pool[: self.retrieval_examples - len(matches)]:
                matches.append(Match(score=0.0, record=rec))
        return matches

    def generate_luna(
        self,
        *,
        chat_name: str,
        context: list[dict[str, str]],
        style_note: str = "",
        profile_text: str = "",
        chat_pk: int | None = None,
        before_pk: int | None = None,
    ) -> tuple[str, str, dict[str, object]]:
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is missing from .env")
        matches = self._retrieve_matches(chat_name, context, chat_pk=chat_pk, before_pk=before_pk)
        instructions, messages = build_live_prompt(
            chat_name=chat_name,
            context=context,
            matches=matches,
            style_note=style_note,
            profile_text=profile_text,
        )
        client = OpenAI(timeout=90.0, max_retries=2)
        response = client.responses.create(
            model=self.luna_model,
            instructions=instructions,
            input=messages,  # type: ignore[arg-type]
            reasoning={"effort": self.reasoning_effort},  # type: ignore[arg-type]
            max_output_tokens=200,
            store=False,
        )
        prompt_payload: dict[str, object] = {
            "instructions": instructions,
            "messages": messages,
            "retrievedCount": len(matches),
        }
        return response.output_text.strip(), self.luna_model, prompt_payload

    def _ensure_local_loaded(self) -> tuple[Any, Any]:
        if self._mlx_model is None or self._mlx_tokenizer is None:
            from mlx_lm import load

            LOGGER.info("Loading local MLX model: %s", self.local_model_path)
            if self.local_adapter_path:
                self._mlx_model, self._mlx_tokenizer = load(
                    self.local_model_path, adapter_path=self.local_adapter_path
                )
            else:
                self._mlx_model, self._mlx_tokenizer = load(self.local_model_path)
        return self._mlx_model, self._mlx_tokenizer

    def generate_local(
        self,
        *,
        chat_name: str,
        context: list[dict[str, str]],
        style_note: str = "",
        profile_text: str = "",
        chat_pk: int | None = None,
        before_pk: int | None = None,
    ) -> tuple[str, str, dict[str, object]]:
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        matches = self._retrieve_matches(chat_name, context, chat_pk=chat_pk, before_pk=before_pk)
        instructions, user_messages = build_live_prompt(
            chat_name=chat_name,
            context=context,
            matches=matches,
            style_note=style_note,
            profile_text=profile_text,
        )
        messages = [{"role": "system", "content": instructions}, *user_messages]
        with self._local_lock:
            model, tokenizer = self._ensure_local_loaded()
            try:
                prompt = tokenizer.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
                )
            except TypeError:
                prompt = tokenizer.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=False
                )
            sampler = make_sampler(temp=self.local_temperature, top_p=0.9, min_p=0.05)
            raw = generate(model, tokenizer, prompt=prompt, max_tokens=160, sampler=sampler)
        label = Path(self.local_model_path).name
        if self.local_adapter_path:
            label = f"{label}+{Path(self.local_adapter_path).name}"
        prompt_payload: dict[str, object] = {
            "instructions": instructions,
            "messages": user_messages,
            "retrievedCount": len(matches),
        }
        return clean_generated_reply(raw), label, prompt_payload

    def generate_profile(
        self,
        *,
        chat_name: str,
        recent_turns: list[dict[str, str]],
        existing_profile: str = "",
        use_local: bool = False,
    ) -> str:
        """Build or incrementally update a compact contact profile (respecting local-only privacy)."""
        transcript = format_dated_transcript(recent_turns, chat_name)
        if len(transcript) > 20_000:
            transcript = transcript[-20_000:].lstrip()
        parts = [f"Contact name: {chat_name}"]
        if existing_profile.strip():
            parts.append(f"Existing profile (update, drop resolved items, keep concise):\n{existing_profile.strip()}")
        parts.append(f"Recent WhatsApp transcript:\n{transcript}")
        parts.append("Return only the updated concise profile.")
        user_content = "\n\n".join(parts)

        if use_local:
            from mlx_lm import generate
            from mlx_lm.sample_utils import make_sampler

            messages = [
                {"role": "system", "content": PROFILE_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ]
            with self._local_lock:
                model, tokenizer = self._ensure_local_loaded()
                try:
                    prompt = tokenizer.apply_chat_template(
                        messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
                    )
                except TypeError:
                    prompt = tokenizer.apply_chat_template(
                        messages, add_generation_prompt=True, tokenize=False
                    )
                sampler = make_sampler(temp=0.4, top_p=0.9, min_p=0.05)
                raw = generate(model, tokenizer, prompt=prompt, max_tokens=360, sampler=sampler)
            return clean_generated_reply(raw)

        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is missing from .env")
        client = OpenAI(timeout=90.0, max_retries=2)
        response = client.responses.create(
            model=self.luna_model,
            instructions=PROFILE_SYSTEM_PROMPT,
            input=[{"role": "user", "content": user_content}],
            reasoning={"effort": "low"},
            max_output_tokens=360,
            store=False,
        )
        return response.output_text.strip()


class LiveWatcher:
    """Watches ChatStorage.sqlite (read-only), drafts replies, and logs RLHF outcomes."""

    def __init__(
        self,
        *,
        whatsapp_db: Path = DEFAULT_WHATSAPP_DB,
        store: LiveStore,
        generator: LiveDraftGenerator,
        events: EventBus,
        poll_interval: float = 1.5,
        debounce_seconds: float = 4.0,
        coalesce_window_seconds: float = 90.0,
        enable_notifications: bool = True,
    ) -> None:
        self.whatsapp_db = whatsapp_db
        self.store = store
        self.generator = generator
        self.events = events
        self.poll_interval = poll_interval
        self.debounce_seconds = debounce_seconds
        self.coalesce_window_seconds = coalesce_window_seconds
        self.enable_notifications = enable_notifications

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._timer_lock = threading.Lock()
        self._timers: dict[str, threading.Timer] = {}
        self._last_incoming_pk: dict[str, int] = {}
        self._last_pk = 0
        self._last_profile_check = time.monotonic()
        self.last_error = ""
        self.connected = False

    def start(self) -> None:
        try:
            self._last_pk = get_latest_message_pk(self.whatsapp_db)
            self.connected = True
            self.last_error = ""
        except Exception as exc:
            self.connected = False
            self.last_error = str(exc)
            LOGGER.warning("WhatsApp DB not ready at startup: %s", exc)
        self._thread = threading.Thread(target=self._loop, name="whatsapp-watcher", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._timer_lock:
            for timer in self._timers.values():
                timer.cancel()
            self._timers.clear()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                if not self.connected:
                    self._last_pk = get_latest_message_pk(self.whatsapp_db)
                    self.connected = True
                    self.last_error = ""
                    self.events.publish("status", self.status_dict())
                else:
                    new_messages = get_new_messages(self.whatsapp_db, self._last_pk)
                    for message in new_messages:
                        self._last_pk = max(self._last_pk, message.pk)
                        self._handle_message(message)
                    # Periodically check (every 30 min) if any enabled contact needs a daily profile refresh.
                    if time.monotonic() - self._last_profile_check >= 1800:
                        self._last_profile_check = time.monotonic()
                        self._maybe_refresh_stale_profiles()
            except Exception as exc:
                if self.last_error != str(exc):
                    LOGGER.warning("Watcher poll error: %s", exc)
                self.connected = False
                self.last_error = str(exc)
            self._stop_event.wait(self.poll_interval)

    def _handle_message(self, message: LiveMessage) -> None:
        policy = self.store.get_policy(message.chat_jid)
        mode = str(policy["mode"])

        if message.is_from_me:
            self._cancel_timer(message.chat_jid)
            resolved = self.store.resolve_drafts_for_sent_message(
                chat_jid=message.chat_jid,
                sent_pk=message.pk,
                sent_text=message.text,
                sent_at=message.timestamp,
                coalesce_window_seconds=self.coalesce_window_seconds,
                min_coalesce_sent_pk=self._last_incoming_pk.get(message.chat_jid, 0),
            )
            for draft in resolved:
                self.events.publish("draft_resolved", draft)
            return

        self._last_incoming_pk[message.chat_jid] = max(
            self._last_incoming_pk.get(message.chat_jid, 0), message.pk
        )

        if mode == "off":
            return

        self._schedule_draft(message)

    def _cancel_timer(self, chat_jid: str) -> None:
        with self._timer_lock:
            existing = self._timers.pop(chat_jid, None)
        if existing is not None:
            existing.cancel()

    def _schedule_draft(self, message: LiveMessage) -> None:
        with self._timer_lock:
            existing = self._timers.pop(message.chat_jid, None)
            if existing is not None:
                existing.cancel()
            timer = threading.Timer(
                self.debounce_seconds,
                self._run_draft_for_chat,
                kwargs={
                    "chat_pk": message.chat_pk,
                    "chat_jid": message.chat_jid,
                    "chat_name": message.chat_name,
                    "trigger_text": message.text,
                },
            )
            timer.daemon = True
            self._timers[message.chat_jid] = timer
            timer.start()

    def trigger_manual_draft(
        self, chat_jid: str, *, mode_override: str | None = None
    ) -> list[dict[str, object]]:
        chat = find_chat_by_jid(self.whatsapp_db, chat_jid)
        if chat is None:
            raise ValueError(f"Chat not found in WhatsApp DB: {chat_jid}")
        return self._run_draft_for_chat(
            chat_pk=chat.pk,
            chat_jid=chat.jid,
            chat_name=chat.name,
            trigger_text=chat.last_message_text or "(manual trigger)",
            mode_override=mode_override,
            notify_override=False,
        )

    def _run_draft_for_chat(
        self,
        *,
        chat_pk: int,
        chat_jid: str,
        chat_name: str,
        trigger_text: str,
        mode_override: str | None = None,
        notify_override: bool | None = None,
    ) -> list[dict[str, object]]:
        with self._timer_lock:
            self._timers.pop(chat_jid, None)

        policy = self.store.get_policy(chat_jid)
        mode = mode_override or str(policy["mode"])
        if mode == "off":
            return []

        context, latest_pk = get_recent_context(self.whatsapp_db, chat_pk)
        if not context:
            return []
        # If Roland already replied while we were debouncing, skip auto-drafting.
        if mode_override is None and context[-1]["role"] == "assistant":
            return []

        style_note = str(policy.get("styleNote", ""))
        profile_text = str(policy.get("profileText", ""))
        should_notify = (
            notify_override
            if notify_override is not None
            else (self.enable_notifications and bool(policy.get("notify", True)))
        )

        created: list[dict[str, object]] = []
        primary_source = "local" if mode == "local" else "luna"
        try:
            draft = self._generate_and_save(
                source=primary_source,
                chat_pk=chat_pk,
                chat_jid=chat_jid,
                chat_name=chat_name,
                trigger_pk=latest_pk,
                trigger_text=trigger_text,
                context=context,
                style_note=style_note,
                profile_text=profile_text,
                is_shadow=False,
            )
            created.append(draft)
            self.events.publish("draft_created", draft)
            if should_notify:
                send_macos_notification(
                    title=f"Draft for {chat_name}",
                    subtitle=f"{draft['source']} · click Live Assistant to copy",
                    body=str(draft["draftText"]),
                )
        except Exception as exc:
            LOGGER.exception("Primary draft generation failed for %s", chat_name)
            self.events.publish(
                "draft_error", {"chatJid": chat_jid, "chatName": chat_name, "error": str(exc)}
            )

        if mode == "luna_shadow":
            shadow_thread = threading.Thread(
                target=self._run_shadow_local,
                kwargs={
                    "chat_pk": chat_pk,
                    "chat_jid": chat_jid,
                    "chat_name": chat_name,
                    "trigger_pk": latest_pk,
                    "trigger_text": trigger_text,
                    "context": context,
                    "style_note": style_note,
                    "profile_text": profile_text,
                },
                daemon=True,
            )
            shadow_thread.start()

        return created

    def _run_shadow_local(
        self,
        *,
        chat_pk: int,
        chat_jid: str,
        chat_name: str,
        trigger_pk: int,
        trigger_text: str,
        context: list[dict[str, str]],
        style_note: str,
        profile_text: str = "",
    ) -> None:
        try:
            draft = self._generate_and_save(
                source="local",
                chat_pk=chat_pk,
                chat_jid=chat_jid,
                chat_name=chat_name,
                trigger_pk=trigger_pk,
                trigger_text=trigger_text,
                context=context,
                style_note=style_note,
                profile_text=profile_text,
                is_shadow=True,
            )
            self.events.publish("shadow_draft_created", draft)
        except Exception:
            LOGGER.exception("Shadow local draft failed for %s", chat_name)

    def refresh_profile(
        self, chat_jid: str, *, source_override: str | None = None
    ) -> dict[str, object]:
        """Generate or update a contact's profile from their recent WhatsApp messages."""
        chat = find_chat_by_jid(self.whatsapp_db, chat_jid)
        if chat is None:
            raise ValueError(f"Chat not found in WhatsApp DB: {chat_jid}")
        policy = self.store.get_policy(chat_jid)
        profile_source = source_override or str(policy.get("profileSource", "local"))
        use_local = profile_source != "luna"
        recent_turns, latest_pk = get_recent_context(
            self.whatsapp_db, chat.pk, max_turns=80, max_raw_messages=300
        )
        if not recent_turns:
            raise ValueError(f"No messages found for {chat.name}")
        profile = self.generator.generate_profile(
            chat_name=chat.name,
            recent_turns=recent_turns,
            existing_profile=str(policy.get("profileText", "")),
            use_local=use_local,
        )
        updated = self.store.update_profile(
            chat_jid,
            name=chat.name,
            profile_text=profile,
            last_pk=latest_pk,
            profile_source=profile_source,
            is_group=chat.is_group,
        )
        self.events.publish("policy_updated", updated)
        return updated

    def _maybe_refresh_stale_profiles(self, *, max_age_hours: float = 24.0) -> None:
        now = datetime.now().astimezone()
        cutoff = now - timedelta(hours=max_age_hours)
        for jid, policy in self.store.list_policies().items():
            if policy.get("mode") == "off":
                continue
            # Only auto-refresh contacts whose profile you've already opted into building.
            if not str(policy.get("profileText", "")).strip():
                continue
            updated_raw = str(policy.get("profileUpdatedAt", ""))
            is_stale = True
            if updated_raw:
                try:
                    is_stale = datetime.fromisoformat(updated_raw) < cutoff
                except ValueError:
                    is_stale = True
            if not is_stale:
                continue
            chat = find_chat_by_jid(self.whatsapp_db, jid)
            if chat is None:
                continue
            _, latest_pk = get_recent_context(self.whatsapp_db, chat.pk, max_turns=2, max_raw_messages=5)
            last_profile_pk = int(policy.get("profileLastPk") or 0)
            if latest_pk <= last_profile_pk:
                continue
            threading.Thread(
                target=self._safe_refresh_profile, args=(jid,), daemon=True
            ).start()
            # Refresh at most one stale profile per 30-min check to avoid GPU spikes.
            break

    def _safe_refresh_profile(self, chat_jid: str) -> None:
        try:
            self.refresh_profile(chat_jid)
        except Exception:
            LOGGER.warning("Background profile refresh failed for %s", chat_jid, exc_info=True)

    def _generate_and_save(
        self,
        *,
        source: str,
        chat_pk: int,
        chat_jid: str,
        chat_name: str,
        trigger_pk: int,
        trigger_text: str,
        context: list[dict[str, str]],
        style_note: str,
        profile_text: str = "",
        is_shadow: bool,
    ) -> dict[str, object]:
        kwargs: dict[str, object] = {
            "chat_name": chat_name,
            "context": context,
            "style_note": style_note,
        }
        fn = self.generator.generate_local if source == "local" else self.generator.generate_luna
        try:
            result = fn(
                chat_pk=chat_pk,
                before_pk=trigger_pk,
                profile_text=profile_text,
                **kwargs,  # type: ignore[arg-type]
            )
        except TypeError:
            result = fn(**kwargs)  # type: ignore[call-arg]
        if len(result) == 3:
            text, model, prompt_payload = result
        else:
            text, model = result
            prompt_payload = None
        return self.store.create_draft(
            chat_jid=chat_jid,
            chat_name=chat_name,
            trigger_pk=trigger_pk,
            trigger_text=trigger_text,
            context=context,
            source=source,
            model=model,
            draft_text=text,
            is_shadow=is_shadow,
            prompt_payload=prompt_payload,
        )

    def status_dict(self) -> dict[str, object]:
        return {
            "connected": self.connected,
            "whatsappDb": str(self.whatsapp_db),
            "lastPk": self._last_pk,
            "lastError": self.last_error,
            "lunaModel": self.generator.luna_model,
            "localModel": self.generator.local_model_path,
            "notificationsEnabled": self.enable_notifications,
            "stats": self.store.rlhf_stats(),
        }
