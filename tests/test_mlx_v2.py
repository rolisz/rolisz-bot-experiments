from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rolisz_bot.dataset import make_examples
from rolisz_bot.mlx_v2 import (
    chat_header,
    match_fixed_case,
    select_fresh_cases,
    select_v2_training,
    v2_messages,
)
from rolisz_bot.whatsapp import parse_whatsapp_file


def parse(text: str):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "WhatsApp Chat with Family B.txt"
        path.write_text(text, encoding="utf-8")
        return parse_whatsapp_file(path)


def record(identifier: str, conversation: str, response: str, at: str, **extra):
    return {
        "id": identifier,
        "conversation": conversation,
        "response": response,
        "target_at": at,
        "split": "train",
        "context": [{"role": "user", "content": "hi"}],
        "response_delay_seconds": 60,
        **extra,
    }


class MediaPlaceholderTests(unittest.TestCase):
    CHAT = (
        "[01.08.2026, 22:00:00] Family B: Nezd\n"
        "[01.08.2026, 22:00:30] Family B: <Media omitted>\n"
        "[01.08.2026, 22:01:00] Roland Szabo: <Media omitted>\n"
        "[01.08.2026, 22:01:10] Roland Szabo: Szep!\n"
        "[01.08.2026, 22:02:00] Family B: Voice call, 4 min\n"
        "[01.08.2026, 22:03:00] Roland Szabo: Pa\n"
    )

    def test_placeholders_are_visible_context_but_never_targets(self):
        examples, _, _ = make_examples(parse(self.CHAT), "Roland Szabo", 12, 6, include_media=True)
        self.assertEqual([item.response for item in examples], ["Szep!", "Pa"])
        self.assertEqual(examples[0].context[0]["content"], "Nezd\n[media]")
        self.assertEqual(examples[1].context[-2]["content"], "[media]\nSzep!")
        self.assertEqual(examples[1].context[-1]["content"], "[call]")

    def test_default_examples_still_drop_media(self):
        examples, _, _ = make_examples(parse(self.CHAT), "Roland Szabo", 12, 6)
        self.assertEqual(examples[0].context[0]["content"], "Nezd")
        self.assertNotIn("[", examples[0].response)


class V2SelectionTests(unittest.TestCase):
    def test_header_names_contact_and_time(self):
        self.assertEqual(
            chat_header("friend_c", "2026-08-01T22:13:00"),
            "WhatsApp chat between Roland Szabo and Friend C.\nSaturday 2026-08-01 22:13",
        )
        messages = v2_messages(record("a", "family_b", "aha", "2026-08-01T22:13:00"))
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant"])

    def test_filters_and_caps(self):
        records = [
            record(f"big-{i}", "friend_a", f"reply {i}", f"2026-01-{i % 28 + 1:02d}T10:00:00")
            for i in range(50)
        ]
        records += [
            record(f"small-{i}", "family_b", "ok" if i < 8 else f"m {i}", f"2026-02-{i + 1:02d}T10:00:00")
            for i in range(10)
        ]
        records += [
            record("late", "family_b", "later", "2026-03-01T10:00:00", response_delay_seconds=7_200),
            record("long", "family_b", "x" * 501, "2026-03-02T10:00:00"),
            record("held-out", "family_b", "val", "2026-03-03T10:00:00", split="validation"),
        ]
        kept, stats = select_v2_training(records, dominance_ratio=2.0, identical_reply_cap=3)
        ids = {item["id"] for item in kept}
        self.assertFalse({"late", "long", "held-out"} & ids)
        self.assertEqual(stats["conversation_cap"], 20)
        self.assertEqual(sum(item["conversation"] == "friend_a" for item in kept), 20)
        self.assertEqual(sum(item["response"] == "ok" for item in kept), 3)

    def test_fresh_cases_skip_seen_train_and_filtered_records(self):
        records = [
            record(f"t{i}", "family_b", f"r{i}", f"2026-05-{i + 1:02d}T10:00:00", split="test")
            for i in range(10)
        ]
        records += [
            record("train", "family_b", "x", "2026-04-01T10:00:00"),
            record("late", "family_b", "x", "2026-04-02T10:00:00", split="test", response_delay_seconds=7_200),
        ]
        seen = {("family_b", "2026-05-01T10:00:00")}
        chosen = select_fresh_cases(records, seen, count=50, seed=1)
        ids = {item["id"] for item in chosen}
        self.assertEqual(ids, {f"t{i}" for i in range(1, 10)})
        self.assertEqual(
            [item["id"] for item in select_fresh_cases(records, seen, count=3, seed=1)],
            [item["id"] for item in select_fresh_cases(records, seen, count=3, seed=1)],
        )

    def test_fixed_case_matching_prefers_exact_then_prefix(self):
        case = {"id": "c", "expected": "first\nsecond"}
        exact = {"response": "first\nsecond"}
        prefix = {"response": "first"}
        other = {"response": "nope"}
        self.assertIs(match_fixed_case(case, [prefix, exact]), exact)
        self.assertIs(match_fixed_case(case, [other, prefix]), prefix)
        with self.assertRaises(ValueError):
            match_fixed_case(case, [other])


if __name__ == "__main__":
    unittest.main()
