from __future__ import annotations

import sqlite3
import tempfile
import time
import unittest
from pathlib import Path

from rolisz_bot.live_engine import EventBus, LiveDraftGenerator, LiveWatcher, build_live_prompt
from rolisz_bot.live_store import LiveStore, classify_outcome, dpo_noise_reason
from rolisz_bot.whatsapp_db import (
    get_chat_history_examples,
    get_latest_message_pk,
    get_new_messages,
    get_recent_context,
    is_encoded_payload,
    list_chats,
)


def _create_fake_whatsapp_db(path: Path) -> None:
    with sqlite3.connect(path) as conn:
        conn.executescript(
            """
            CREATE TABLE ZWACHATSESSION (
                Z_PK INTEGER PRIMARY KEY,
                ZCONTACTJID VARCHAR,
                ZPARTNERNAME VARCHAR,
                ZSESSIONTYPE INTEGER,
                ZLASTMESSAGEDATE TIMESTAMP,
                ZLASTMESSAGETEXT VARCHAR,
                ZMESSAGECOUNTER INTEGER,
                ZREMOVED INTEGER DEFAULT 0,
                ZHIDDEN INTEGER DEFAULT 0
            );
            CREATE TABLE ZWAMESSAGE (
                Z_PK INTEGER PRIMARY KEY,
                ZCHATSESSION INTEGER,
                ZISFROMME INTEGER,
                ZTEXT VARCHAR,
                ZMESSAGEDATE TIMESTAMP,
                ZMESSAGETYPE INTEGER DEFAULT 0
            );
            """
        )
        # Timestamps are seconds since 2001-01-01 UTC.
        base = 780_000_000.0
        conn.execute(
            """
            INSERT INTO ZWACHATSESSION
                (Z_PK, ZCONTACTJID, ZPARTNERNAME, ZSESSIONTYPE, ZLASTMESSAGEDATE, ZLASTMESSAGETEXT, ZMESSAGECOUNTER)
            VALUES
                (1, '00000000001@s.whatsapp.net', 'Friend A', 0, ?, 'Ajungi pe la 7?', 4),
                (2, '120363000@g.us', 'Family Group', 1, ?, 'Salut', 2)
            """,
            (base + 30_000, base + 10_000),
        )
        conn.executemany(
            """
            INSERT INTO ZWAMESSAGE (Z_PK, ZCHATSESSION, ZISFROMME, ZTEXT, ZMESSAGEDATE, ZMESSAGETYPE)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [
                (1, 1, 0, "Neata", base, 0),
                (2, 1, 1, "Neata!", base + 60, 0),
                # 8 hours later -> should trigger a session-gap marker without dropping earlier turns.
                (3, 1, 0, "Ajungi pe la 7?", base + 8 * 3600, 0),
                (4, 1, 0, "Sa iau paine?", base + 8 * 3600 + 30, 0),
            ],
        )


class _StubGenerator:
    luna_model = "gpt-6-luna-test"
    local_model_path = "models/stub-local"

    def generate_luna(self, *, chat_name: str, context: list[dict[str, str]], style_note: str = "") -> tuple[str, str]:
        return f"luna reply to {chat_name}", self.luna_model

    def generate_local(self, *, chat_name: str, context: list[dict[str, str]], style_note: str = "") -> tuple[str, str]:
        return f"local reply to {chat_name}", "stub-local"

    def generate_profile(
        self,
        *,
        chat_name: str,
        recent_turns: list[dict[str, str]],
        existing_profile: str = "",
        use_local: bool = False,
    ) -> str:
        return f"- Relationship: {chat_name} (local={use_local}, turns={len(recent_turns)})"


class LiveAssistantTests(unittest.TestCase):
    def test_whatsapp_db_reads_chats_and_cross_session_context(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "ChatStorage.sqlite"
            _create_fake_whatsapp_db(db)

            dms = list_chats(db, include_groups=False)
            self.assertEqual(len(dms), 1)
            self.assertEqual(dms[0].name, "Friend A")

            all_chats = list_chats(db, include_groups=True)
            self.assertEqual(len(all_chats), 2)

            self.assertEqual(get_latest_message_pk(db), 4)
            new_msgs = get_new_messages(db, after_pk=2)
            self.assertEqual([m.pk for m in new_msgs], [3, 4])

            ctx, latest_pk = get_recent_context(db, chat_pk=1, gap_hours=6.0)
            self.assertEqual(latest_pk, 4)
            self.assertEqual(len(ctx), 3)
            self.assertEqual(ctx[0]["content"], "Neata")
            self.assertEqual(ctx[1]["content"], "Neata!")
            # Consecutive messages within 5 min merged, with real ISO timestamps (no relative gap prefix).
            self.assertEqual(ctx[2]["content"], "Ajungi pe la 7?\nSa iau paine?")
            self.assertTrue(ctx[0]["timestamp"])
            self.assertTrue(ctx[2]["timestamp"])
            self.assertNotEqual(ctx[0]["timestamp"], ctx[2]["timestamp"])

    def test_live_store_policies_and_rlhf_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LiveStore(Path(tmp) / "live_rlhf.sqlite")
            jid = "00000000001@s.whatsapp.net"

            # Default-off policy for unknown contacts.
            self.assertEqual(store.get_policy(jid)["mode"], "off")

            policy = store.upsert_policy(
                jid, name="Friend A", mode="luna_shadow", notify=True, style_note="no diacritics"
            )
            self.assertEqual(policy["mode"], "luna_shadow")
            self.assertEqual(policy["styleNote"], "no diacritics")

            d1 = store.create_draft(
                chat_jid=jid,
                chat_name="Friend A",
                trigger_pk=4,
                trigger_text="Ajungi pe la 7?",
                context=[{"role": "user", "content": "Ajungi pe la 7?"}],
                source="luna",
                model="gpt-6-luna",
                draft_text="Da, ajung pe la 7, ia te rog paine",
            )
            d2 = store.create_draft(
                chat_jid=jid,
                chat_name="Friend A",
                trigger_pk=4,
                trigger_text="Ajungi pe la 7?",
                context=[{"role": "user", "content": "Ajungi pe la 7?"}],
                source="local",
                model="Qwen3.8-27B",
                draft_text="Ok bine",
                is_shadow=True,
            )

            resolved = store.resolve_drafts_for_sent_message(
                chat_jid=jid,
                sent_pk=5,
                sent_text="Da, ajung pe la 7, ia paine",
                sent_at="2026-11-28T20:50:00+02:00",
            )
            self.assertEqual(len(resolved), 2)
            by_id = {d["id"]: d for d in resolved}
            self.assertEqual(by_id[d1["id"]]["outcome"], "edited")
            self.assertEqual(by_id[d2["id"]]["outcome"], "ignored")

            pairs = store.export_dpo_pairs()
            self.assertEqual(len(pairs), 2)

            # Marking off-screen excludes from DPO export.
            store.set_draft_feedback(int(d2["id"]), "off_screen")
            self.assertEqual(len(store.export_dpo_pairs()), 1)

    def test_outcome_classification(self) -> None:
        self.assertEqual(classify_outcome("Oki, vin acum", "oki, vin acum")[0], "accepted")
        self.assertEqual(classify_outcome("Da, vin pe la 7", "Da, vin la 7:30")[0], "edited")
        self.assertEqual(classify_outcome("Nu stiu inca", "Ai luat painea de la magazin?")[0], "ignored")

    def test_prompt_includes_style_note(self) -> None:
        instructions, messages = build_live_prompt(
            chat_name="Friend A",
            context=[
                {"role": "user", "content": "Neata", "timestamp": "2026-11-25T10:00:00+02:00"},
                {"role": "assistant", "content": "Neata!", "timestamp": "2026-11-25T10:01:00+02:00"},
                {"role": "user", "content": "Ce faci?", "timestamp": "2026-11-28T21:30:00+02:00"},
            ],
            matches=[],
            style_note="Keep it under 10 words, no diacritics.",
        )
        self.assertIn("Keep it under 10 words, no diacritics.", instructions)
        self.assertEqual(len(messages), 1)
        body = messages[0]["content"]
        self.assertIn("Current time:", body)
        self.assertIn("--- Wed, 25 Nov 2026 · 10:00 ---", body)
        self.assertIn("--- Sat, 28 Nov 2026 · 21:30 ---", body)
        self.assertIn("Friend A (other person): Ce faci?", body)

    def test_live_db_fewshot_retrieval_works_without_txt_exports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wa_db = Path(tmp) / "ChatStorage.sqlite"
            _create_fake_whatsapp_db(wa_db)
            # Add enough historical turns for a contact not in any .txt export.
            with sqlite3.connect(wa_db) as conn:
                base = 770_000_000.0
                rows = []
                pk = 10
                for i in range(6):
                    t = base + i * 7200
                    rows.append((pk, 1, 0, f"Salut, mergem la cafea maine {i}?", t, 0))
                    rows.append((pk + 1, 1, 1, f"Da, suna super fain, pe la 10 {i}", t + 60, 0))
                    pk += 2
                conn.executemany(
                    "INSERT INTO ZWAMESSAGE (Z_PK, ZCHATSESSION, ZISFROMME, ZTEXT, ZMESSAGEDATE, ZMESSAGETYPE) VALUES (?, ?, ?, ?, ?, ?)",
                    rows,
                )
            examples = get_chat_history_examples(wa_db, chat_pk=1, chat_name="Flavia")
            self.assertGreaterEqual(len(examples), 5)

            gen = LiveDraftGenerator(whatsapp_db=wa_db, examples_path=None, retrieval_examples=5)
            matches = gen._retrieve_matches(
                "Flavia",
                [{"role": "user", "content": "Mergem la cafea?"}],
                chat_pk=1,
                before_pk=200,
            )
            self.assertEqual(len(matches), 5)

    def test_contact_profile_injects_into_prompt_and_refreshes(self) -> None:
        instructions, _ = build_live_prompt(
            chat_name="Friend A",
            context=[{"role": "user", "content": "Ce faci?", "timestamp": "2026-11-28T21:30:00+02:00"}],
            matches=[],
            profile_text="- Wife, kids Anna and Bella\n- Casual RO, no diacritics",
        )
        self.assertIn("Contact profile for Friend A:", instructions)
        self.assertIn("Anna and Bella", instructions)

        with tempfile.TemporaryDirectory() as tmp:
            wa_db = Path(tmp) / "ChatStorage.sqlite"
            _create_fake_whatsapp_db(wa_db)
            store = LiveStore(Path(tmp) / "live_rlhf.sqlite")
            jid = "00000000001@s.whatsapp.net"
            store.upsert_policy(jid, name="Friend A", mode="local", notify=False)
            watcher = LiveWatcher(
                whatsapp_db=wa_db,
                store=store,
                generator=_StubGenerator(),  # type: ignore[arg-type]
                events=EventBus(),
                enable_notifications=False,
            )
            updated = watcher.refresh_profile(jid)
            self.assertIn("local=True", str(updated["profileText"]))
            self.assertTrue(updated["profileUpdatedAt"])
            self.assertEqual(updated["profileLastPk"], 4)

    def test_watcher_drafts_and_resolves_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wa_db = Path(tmp) / "ChatStorage.sqlite"
            _create_fake_whatsapp_db(wa_db)
            store = LiveStore(Path(tmp) / "live_rlhf.sqlite")
            jid = "00000000001@s.whatsapp.net"
            store.upsert_policy(jid, name="Friend A", mode="luna_shadow", notify=False)

            events = EventBus()
            sub = events.subscribe()
            watcher = LiveWatcher(
                whatsapp_db=wa_db,
                store=store,
                generator=_StubGenerator(),  # type: ignore[arg-type]
                events=events,
                poll_interval=0.05,
                debounce_seconds=0.08,
                enable_notifications=False,
            )
            watcher.start()
            try:
                # Simulate an incoming message in ChatStorage.sqlite.
                with sqlite3.connect(wa_db) as conn:
                    conn.execute(
                        "INSERT INTO ZWAMESSAGE (Z_PK, ZCHATSESSION, ZISFROMME, ZTEXT, ZMESSAGEDATE, ZMESSAGETYPE) VALUES (5, 1, 0, 'Esti pe drum?', 780030000, 0)"
                    )
                time.sleep(0.35)
                all_drafts = store.list_drafts(include_shadow=True)
                self.assertEqual(len(all_drafts), 2)
                self.assertEqual({d["source"] for d in all_drafts}, {"luna", "local"})

                # Simulate Roland replying in WhatsApp -> auto-resolves both drafts.
                with sqlite3.connect(wa_db) as conn:
                    conn.execute(
                        "INSERT INTO ZWAMESSAGE (Z_PK, ZCHATSESSION, ZISFROMME, ZTEXT, ZMESSAGEDATE, ZMESSAGETYPE) VALUES (6, 1, 1, 'Da, ajung in 5 min', 780030060, 0)"
                    )
                time.sleep(0.25)
                resolved = store.list_drafts(include_shadow=True)
                self.assertTrue(all(d["status"] == "sent" for d in resolved))
                self.assertEqual(store.rlhf_stats()["dpoReady"], 2)
                self.assertFalse(sub.empty())

                # Simulate Roland sending a quick follow-up bubble -> coalesces onto both resolved drafts.
                with sqlite3.connect(wa_db) as conn:
                    conn.execute(
                        "INSERT INTO ZWAMESSAGE (Z_PK, ZCHATSESSION, ZISFROMME, ZTEXT, ZMESSAGEDATE, ZMESSAGETYPE) VALUES (7, 1, 1, 'iau si paine', 780030075, 0)"
                    )
                time.sleep(0.25)
                coalesced = store.list_drafts(include_shadow=True)
                self.assertTrue(
                    all(d["sentText"] == "Da, ajung in 5 min\niau si paine" for d in coalesced)
                )
                self.assertTrue(all(d["sentPk"] == 7 for d in coalesced))
            finally:
                watcher.stop()

    def test_protobuf_base64_payloads_are_filtered_in_whatsapp_db(self) -> None:
        sample_b64 = (
            "GAAqAggAQPf//////////wFiJDkzRUVBOTI5LTU5QzMtNEY5Qy05NEU1LTYzNzQ2MTdEOEI5NWoU"
            "M0I2Q0JCREZBNDdFNTU5QTlFNDHAAQDKAVIKFDNCQTAy"
        )
        self.assertTrue(is_encoded_payload(sample_b64))
        self.assertFalse(is_encoded_payload("https://example.com/some/very/long/path/without/spaces?a=1&b=2"))
        self.assertFalse(is_encoded_payload("Bine, ajung acuma pe la 7, ne vedem la cafea 🙂"))

        with tempfile.TemporaryDirectory() as tmp:
            wa_db = Path(tmp) / "ChatStorage.sqlite"
            _create_fake_whatsapp_db(wa_db)
            with sqlite3.connect(wa_db) as conn:
                conn.execute(
                    "INSERT INTO ZWAMESSAGE (Z_PK, ZCHATSESSION, ZISFROMME, ZTEXT, ZMESSAGEDATE, ZMESSAGETYPE) VALUES (5, 1, 0, ?, 780030100, 0)",
                    (sample_b64,),
                )
            new_msgs = get_new_messages(wa_db, after_pk=4)
            self.assertEqual(new_msgs, [])
            ctx, _ = get_recent_context(wa_db, chat_pk=1)
            self.assertFalse(any(sample_b64 in item["content"] for item in ctx))

    def test_dpo_export_filters_noisy_pairs(self) -> None:
        sample_b64 = (
            "GAAqAggAQPf//////////wFiJDkzRUVBOTI5LTU5QzMtNEY5Qy05NEU1LTYzNzQ2MTdEOEI5NWoU"
            "M0I2Q0JCREZBNDdFNTU5QTlFNDHAAQDKAVIKFDNCQTAy"
        )
        with tempfile.TemporaryDirectory() as tmp:
            store = LiveStore(Path(tmp) / "live_rlhf.sqlite")
            jid = "00000000001@s.whatsapp.net"

            cases = [
                # Clean pair -> kept.
                ("Ajungi pe la 7?", "Nu cred ca ajung", "Da, ajung la 7 😀", 10),
                # Media trigger -> filtered.
                ("[media]", ":))) ce-i asta?", "puf-uri?", 11),
                # Media sent -> filtered.
                ("Ce faci?", "Lucrez", "[media]", 12),
                # Empty draft -> filtered.
                ("Ce zice?", "", "A zis ca vine", 13),
                # Base64 protobuf trigger -> filtered.
                (sample_b64, "Bine, lucrez", "Bine, zi libera", 14),
                # Corrupted unassigned plane unicode -> filtered.
                ("Veniti?", "Venim dupa adunare \U0005ffff", "Bine, va scriu", 15),
            ]
            for idx, (trig, draft_text, sent_text, pk) in enumerate(cases, start=1):
                store.create_draft(
                    chat_jid=jid,
                    chat_name="Friend A",
                    trigger_pk=pk * 10,
                    trigger_text=trig,
                    context=[{"role": "user", "content": trig}],
                    source="local",
                    model="gemma",
                    draft_text=draft_text,
                )
                store.resolve_drafts_for_sent_message(
                    chat_jid=jid,
                    sent_pk=pk * 10 + 1,
                    sent_text=sent_text,
                    sent_at=f"2026-12-03T12:{idx:02d}:00+02:00",
                    coalesce_window_seconds=0.0,
                )

            clean_pairs = store.export_dpo_pairs()
            self.assertEqual(len(clean_pairs), 1)
            self.assertEqual(clean_pairs[0]["chosen"], "Da, ajung la 7 😀")

            all_pairs = store.export_dpo_pairs(include_noisy=True)
            self.assertEqual(len(all_pairs), 6)

            stats = store.rlhf_stats()
            self.assertEqual(stats["dpoReady"], 1)
            self.assertEqual(stats["dpoFilteredOut"], 5)

            # Verify valid flag emoji with Plane 14 tag chars is NOT flagged as corrupted.
            self.assertIsNone(
                dpo_noise_reason(
                    {"trigger_text": "Salut", "draft_text": "Salut 🏴󠁧󠁢󠁥󠁮󠁧󠁿", "sent_text": "Buna"}
                )
            )

    def test_outgoing_multi_bubble_coalescing_rules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LiveStore(Path(tmp) / "live_rlhf.sqlite")
            jid = "00000000001@s.whatsapp.net"

            draft = store.create_draft(
                chat_jid=jid,
                chat_name="Friend A",
                trigger_pk=10,
                trigger_text="Ajungi pe la 7?",
                context=[{"role": "user", "content": "Ajungi pe la 7?"}],
                source="local",
                model="gemma",
                draft_text="Da\nAjung pe la 7",
            )

            # First bubble alone looks ignored.
            first = store.resolve_drafts_for_sent_message(
                chat_jid=jid,
                sent_pk=11,
                sent_text="Da",
                sent_at="2026-12-03T12:00:00+02:00",
            )
            self.assertEqual(len(first), 1)
            self.assertEqual(first[0]["outcome"], "ignored")

            # Second bubble 15s later coalesces and flips outcome to accepted!
            second = store.resolve_drafts_for_sent_message(
                chat_jid=jid,
                sent_pk=12,
                sent_text="Ajung pe la 7",
                sent_at="2026-12-03T12:00:15+02:00",
            )
            self.assertEqual(len(second), 1)
            self.assertEqual(second[0]["sentText"], "Da\nAjung pe la 7")
            self.assertEqual(second[0]["outcome"], "accepted")

            # Bubble arriving after an intervening incoming message (min_coalesce_sent_pk=13) must NOT coalesce.
            blocked_by_incoming = store.resolve_drafts_for_sent_message(
                chat_jid=jid,
                sent_pk=14,
                sent_text="Mai iau ceva",
                sent_at="2026-12-03T12:00:30+02:00",
                min_coalesce_sent_pk=13,
            )
            self.assertEqual(blocked_by_incoming, [])

            # Bubble arriving outside coalesce window (>90s) must NOT coalesce.
            too_late = store.resolve_drafts_for_sent_message(
                chat_jid=jid,
                sent_pk=15,
                sent_text="Apropo",
                sent_at="2026-12-03T12:05:00+02:00",
            )
            self.assertEqual(too_late, [])

            # Final state still has only the 2 coalesced bubbles.
            final_draft = store.get_draft(int(draft["id"]))
            assert final_draft is not None
            self.assertEqual(final_draft["sentText"], "Da\nAjung pe la 7")


if __name__ == "__main__":
    unittest.main()
