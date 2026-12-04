from __future__ import annotations

import json
import logging
import queue
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from dotenv import load_dotenv

from .live_engine import (
    EventBus,
    LiveDraftGenerator,
    LiveWatcher,
    copy_to_clipboard,
    send_macos_notification,
)
from .live_store import LiveStore
from .whatsapp_db import DEFAULT_WHATSAPP_DB, find_chat_by_jid, get_recent_context, list_chats


LOGGER = logging.getLogger(__name__)


class LiveAssistantHandler(SimpleHTTPRequestHandler):
    def __init__(
        self,
        *args: object,
        directory: str,
        store: LiveStore,
        watcher: LiveWatcher,
        events: EventBus,
        **kwargs: object,
    ) -> None:
        self.store = store
        self.watcher = watcher
        self.events = events
        super().__init__(*args, directory=directory, **kwargs)  # type: ignore[arg-type]

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        LOGGER.debug(format, *args)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        params = parse_qs(parsed.query)

        if path == "/":
            self.send_response(302)
            self.send_header("Location", "/live.html")
            self.end_headers()
            return

        if path == "/api/status":
            self._write_json(self.watcher.status_dict())
            return

        if path == "/api/contacts":
            include_groups = params.get("include_groups", ["0"])[0] in {"1", "true", "yes"}
            self._handle_list_contacts(include_groups=include_groups)
            return

        if path == "/api/contacts/context":
            jid = params.get("jid", [""])[0]
            limit = min(40, max(4, int(params.get("limit", ["18"])[0])))
            self._handle_contact_context(jid=jid, max_turns=limit)
            return

        if path == "/api/drafts":
            include_shadow = params.get("include_shadow", ["0"])[0] in {"1", "true", "yes"}
            limit = min(200, max(1, int(params.get("limit", ["60"])[0])))
            self._write_json(
                {
                    "drafts": self.store.list_drafts(limit=limit, include_shadow=include_shadow),
                    "stats": self.store.rlhf_stats(),
                }
            )
            return

        if path == "/api/rlhf/export":
            source = params.get("source", [""])[0] or None
            pairs = self.store.export_dpo_pairs(source=source)
            body = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in pairs).encode(
                "utf-8"
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Content-Disposition", 'attachment; filename="live_rlhf_dpo.jsonl"')
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/events":
            self._handle_sse()
            return

        super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            body = self._read_json()
            if path == "/api/contacts/policy":
                policy = self.store.upsert_policy(
                    jid=str(body["jid"]),
                    name=str(body.get("name", body["jid"])),
                    is_group=bool(body.get("isGroup", False)),
                    mode=str(body.get("mode", "off")),
                    notify=bool(body.get("notify", True)),
                    style_note=str(body.get("styleNote", "")),
                )
                self.events.publish("policy_updated", policy)
                self._write_json({"policy": policy, "stats": self.store.rlhf_stats()})
                return

            if path == "/api/contacts/profile":
                policy = self.store.update_profile(
                    jid=str(body["jid"]),
                    name=str(body.get("name", body["jid"])),
                    profile_text=str(body["profileText"]) if "profileText" in body else None,
                    profile_source=str(body["profileSource"]) if "profileSource" in body else None,
                    is_group=bool(body.get("isGroup", False)),
                )
                self.events.publish("policy_updated", policy)
                self._write_json({"policy": policy})
                return

            if path == "/api/contacts/profile/refresh":
                src = body.get("profileSource")
                policy = self.watcher.refresh_profile(
                    str(body["jid"]),
                    source_override=str(src) if src else None,
                )
                self._write_json({"policy": policy})
                return

            if path == "/api/drafts/trigger":
                jid = str(body["jid"])
                mode_override = body.get("mode")
                created = self.watcher.trigger_manual_draft(
                    jid,
                    mode_override=str(mode_override) if mode_override else None,
                )
                self._write_json({"drafts": created, "stats": self.store.rlhf_stats()})
                return

            if path == "/api/drafts/feedback":
                draft = self.store.set_draft_feedback(
                    int(body["id"]),
                    str(body.get("feedback", "")),
                )
                self.events.publish("draft_updated", draft)
                self._write_json({"draft": draft, "stats": self.store.rlhf_stats()})
                return

            if path == "/api/drafts/copy":
                text = str(body.get("text", ""))
                open_wa = bool(body.get("openWhatsApp", False))
                copy_to_clipboard(text, open_whatsapp=open_wa)
                self._write_json({"copied": True})
                return

            if path == "/api/notify/test":
                ok = send_macos_notification(
                    title="rolisz_bot Live",
                    subtitle="Notifications are working",
                    body="You'll see draft replies here when enabled contacts text you.",
                )
                self._write_json({"sent": ok})
                return

            self.send_error(404)
        except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
            self._write_json({"error": str(exc)}, status=400)
        except Exception as exc:
            LOGGER.exception("Live API request failed: %s", path)
            self._write_json({"error": str(exc)}, status=500)

    def _handle_list_contacts(self, *, include_groups: bool) -> None:
        policies = self.store.list_policies()
        try:
            chats = list_chats(self.watcher.whatsapp_db, include_groups=include_groups)
            db_error = ""
        except Exception as exc:
            chats = []
            db_error = str(exc)

        contacts: list[dict[str, object]] = []
        seen: set[str] = set()
        for chat in chats:
            seen.add(chat.jid)
            policy = policies.get(chat.jid)
            contacts.append(
                {
                    "jid": chat.jid,
                    "name": chat.name,
                    "isGroup": chat.is_group,
                    "lastMessageAt": chat.last_message_at,
                    "lastMessageText": chat.last_message_text,
                    "messageCount": chat.message_count,
                    "mode": policy["mode"] if policy else "off",
                    "notify": policy["notify"] if policy else True,
                    "styleNote": policy["styleNote"] if policy else "",
                    "profileText": policy["profileText"] if policy else "",
                    "profileUpdatedAt": policy["profileUpdatedAt"] if policy else "",
                    "profileSource": policy["profileSource"] if policy else "local",
                }
            )
        # Keep any configured contacts even if DB wasn't readable.
        for jid, policy in policies.items():
            if jid in seen:
                continue
            if not include_groups and policy["isGroup"]:
                continue
            contacts.append(
                {
                    "jid": jid,
                    "name": policy["name"],
                    "isGroup": policy["isGroup"],
                    "lastMessageAt": "",
                    "lastMessageText": "",
                    "messageCount": 0,
                    "mode": policy["mode"],
                    "notify": policy["notify"],
                    "styleNote": policy["styleNote"],
                    "profileText": policy["profileText"],
                    "profileUpdatedAt": policy["profileUpdatedAt"],
                    "profileSource": policy["profileSource"],
                }
            )
        self._write_json({"contacts": contacts, "dbError": db_error})

    def _handle_contact_context(self, *, jid: str, max_turns: int) -> None:
        if not jid:
            self._write_json({"error": "Missing jid parameter."}, status=400)
            return
        try:
            chat = find_chat_by_jid(self.watcher.whatsapp_db, jid)
            if chat is None:
                self._write_json({"error": f"Chat not found: {jid}"}, status=404)
                return
            context, latest_pk = get_recent_context(
                self.watcher.whatsapp_db, chat.pk, max_turns=max_turns
            )
            self._write_json(
                {
                    "chat": chat.to_dict(),
                    "context": context,
                    "latestPk": latest_pk,
                }
            )
        except Exception as exc:
            self._write_json({"error": str(exc)}, status=500)

    def _handle_sse(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        subscriber = self.events.subscribe()
        try:
            init_payload = json.dumps(self.watcher.status_dict(), ensure_ascii=False)
            self.wfile.write(f"event: status\ndata: {init_payload}\n\n".encode("utf-8"))
            self.wfile.flush()
            while True:
                try:
                    event = subscriber.get(timeout=20.0)
                    payload = json.dumps(event["data"], ensure_ascii=False)
                    chunk = f"event: {event['type']}\ndata: {payload}\n\n".encode("utf-8")
                    self.wfile.write(chunk)
                    self.wfile.flush()
                except queue.Empty:
                    self.wfile.write(b": heartbeat\n\n")
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            self.events.unsubscribe(subscriber)

    def _read_json(self, max_bytes: int = 200_000) -> dict[str, object]:
        length = int(self.headers.get("Content-Length", "0"))
        if length == 0:
            return {}
        if length < 0 or length > max_bytes:
            raise ValueError("Invalid request size.")
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Request body must be a JSON object.")
        return payload

    def _write_json(self, payload: dict[str, object], status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    def handle_error(self, request: object, client_address: object) -> None:
        import sys

        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


def serve_live_assistant(
    *,
    app_dir: Path = Path("review_app"),
    whatsapp_db: Path = DEFAULT_WHATSAPP_DB,
    rlhf_db: Path = Path("artifacts/live_rlhf.sqlite"),
    examples_path: Path = Path("artifacts/v2/examples.jsonl"),
    env_file: Path = Path(".env"),
    luna_model: str = "gpt-6-luna",
    reasoning_effort: str = "low",
    retrieval_examples: int = 5,
    local_model: str = "models/Qwen3.8-27B-4bit",
    local_adapter: str | None = None,
    poll_interval: float = 1.5,
    debounce_seconds: float = 4.0,
    enable_notifications: bool = True,
    host: str = "127.0.0.1",
    port: int = 8766,
) -> int:
    load_dotenv(env_file)
    resolved_examples = examples_path if examples_path.exists() else Path("artifacts/examples.jsonl")
    store = LiveStore(rlhf_db)
    events = EventBus()
    generator = LiveDraftGenerator(
        whatsapp_db=whatsapp_db,
        examples_path=resolved_examples if resolved_examples.exists() else None,
        luna_model=luna_model,
        reasoning_effort=reasoning_effort,
        retrieval_examples=retrieval_examples,
        local_model_path=local_model,
        local_adapter_path=local_adapter,
    )
    watcher = LiveWatcher(
        whatsapp_db=whatsapp_db,
        store=store,
        generator=generator,
        events=events,
        poll_interval=poll_interval,
        debounce_seconds=debounce_seconds,
        enable_notifications=enable_notifications,
    )
    watcher.start()

    handler = partial(
        LiveAssistantHandler,
        directory=str(app_dir.resolve()),
        store=store,
        watcher=watcher,
        events=events,
    )
    server = _QuietThreadingHTTPServer((host, port), handler)
    print(f"Live WhatsApp Assistant: http://{host}:{port}/live.html", flush=True)
    print(f"Watching (read-only):    {whatsapp_db}", flush=True)
    print(f"RLHF store:              {rlhf_db}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        watcher.stop()
        server.server_close()
    return 0
