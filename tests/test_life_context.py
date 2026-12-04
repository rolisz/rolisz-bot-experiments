from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from rolisz_bot.context_eval import build_fixed_cases
from rolisz_bot.life_context import (
    LifeTimeline,
    TimelineMessage,
    build_life_context,
    select_life_messages,
)
from rolisz_bot.review_app import build_review_app_data


def message(stamp: str, conversation: str, text: str, is_self: bool = False) -> TimelineMessage:
    return TimelineMessage(
        timestamp=datetime.fromisoformat(stamp),
        conversation=conversation,
        is_self=is_self,
        sender="Roland Szabo" if is_self else conversation,
        text=text,
    )


TARGET = datetime.fromisoformat("2026-08-31T11:07:00")
SESSION_START = datetime.fromisoformat("2026-08-31T10:00:00")


class LifeContextTests(unittest.TestCase):
    def timeline(self) -> LifeTimeline:
        return LifeTimeline(
            [
                message("2026-08-27T09:00:00", "friend_a", "too old"),
                message("2026-08-30T12:00:00", "friend_c", "we leave on Friday", is_self=True),
                message("2026-08-31T09:00:00", "family_a", "earlier session in same chat"),
                message("2026-08-31T10:30:00", "family_a", "current session, already visible"),
                message("2026-08-31T11:06:00", "friend_a", "just before"),
                message("2026-08-31T11:07:00", "friend_a", "same minute as the reply"),
                message("2026-08-31T12:00:00", "friend_a", "after the reply"),
            ]
        )

    def test_selects_only_messages_roland_could_have_seen(self):
        selected = select_life_messages(self.timeline(), "family_a", TARGET, SESSION_START)
        self.assertEqual(
            [item.text for item in selected],
            ["we leave on Friday", "earlier session in same chat", "just before"],
        )

    def test_caps_keep_the_most_recent_messages(self):
        selected = select_life_messages(
            self.timeline(), "family_a", TARGET, SESSION_START, max_messages=2
        )
        self.assertEqual(
            [item.text for item in selected], ["earlier session in same chat", "just before"]
        )

    def test_formatted_context_labels_time_chats_and_speakers(self):
        text, count = build_life_context(self.timeline(), "family_a", TARGET, SESSION_START)
        self.assertEqual(count, 3)
        self.assertIn("<current_time>Monday 2026-08-31 11:07</current_time>", text)
        self.assertIn("## Chat with Friend C", text)
        self.assertIn("Roland (you): we leave on Friday", text)
        self.assertIn("## Earlier in this same chat with Family A", text)
        self.assertNotIn("after the reply", text)

    def test_from_exports_marks_media_and_roland(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "WhatsApp Chat with Friend A.txt"
            path.write_text(
                "[30.08.2026, 12:00:00] Friend A: Hi\n"
                "[30.08.2026, 12:01:00] Roland Szabo: image omitted\n",
                encoding="utf-8",
            )
            timeline = LifeTimeline.from_exports([path], "Roland Szabo")
        self.assertEqual([item.conversation for item in timeline.messages], ["friend_a", "friend_a"])
        self.assertEqual(timeline.messages[1].text, "[media or call]")
        self.assertTrue(timeline.messages[1].is_self)

    def test_fixed_cases_put_background_just_before_the_live_conversation(self):
        case = {
            "id": "case-1",
            "conversation": "family_a",
            "target_at": TARGET.isoformat(),
            "context": [{"role": "user", "content": "The park?"}],
            "expected": "Still green",
        }
        examples = [
            {"id": "case-1", "split": "test", "conversation": "family_a",
             "session_started_at": SESSION_START.isoformat()},
            {"id": "old", "split": "train", "conversation": "family_a", "response": "igen",
             "context": [{"role": "user", "content": "Is the park nice?"}]},
            {"id": "val", "split": "validation", "conversation": "family_a", "response": "no",
             "context": [{"role": "user", "content": "The park?"}]},
        ]
        plain = build_fixed_cases([case], examples, 5, timeline=None)[0]
        with_life = build_fixed_cases([case], examples, 5, timeline=self.timeline())[0]
        self.assertEqual(plain.retrieved_ids, ["old"])
        self.assertEqual(len(with_life.model_input), len(plain.model_input) + 1)
        self.assertIn("BACKGROUND", with_life.model_input[-2]["content"])
        self.assertIn("CURRENT CONVERSATION", with_life.model_input[-1]["content"])
        self.assertEqual(with_life.record["response"], "Still green")

    def test_review_app_adds_luna_fixed_modes_first_with_own_positions(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "results.jsonl"
            source.write_text(
                "".join(
                    json.dumps({"id": f"case-{index}", "conversation": "friend", "context": [],
                                "expected": "real", "generated": "model", "model": "gpt-6-luna"})
                    + "\n"
                    for index in range(20)
                ),
                encoding="utf-8",
            )
            payload = build_review_app_data(
                source,
                source,
                Path(directory) / "data.private.js",
                luna_fixed_results_path=source,
                luna_context_results_path=source,
            )
        ids = [mode["id"] for mode in payload["modes"]]
        self.assertEqual(ids[:2], ["luna-fixed", "luna-life"])
        self.assertEqual(payload["defaultMode"], "luna-fixed")
        self.assertEqual(payload["modes"][1]["model"], "Luna (+ life context)")
        positions = [
            [case["sourceA"] for case in mode["cases"]] for mode in payload["modes"][:2]
        ]
        self.assertNotEqual(positions[0], positions[1])


if __name__ == "__main__":
    unittest.main()
