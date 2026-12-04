from __future__ import annotations

import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from rolisz_bot.cli import ReviewAppHandler, discover_input_paths
from rolisz_bot.checkpoint_review import clean_generated_reply, replies_are_identical
from rolisz_bot.dataset import (
    Example,
    assign_chronological_splits,
    conversation_name,
    dominance_capped_training_set,
    make_examples,
)
from rolisz_bot.evaluation import (
    build_eval_cases,
    select_across_history_records,
    select_validation_records,
)
from rolisz_bot.fixed_eval import _select_two
from rolisz_bot.prompt_builder import build_interactive_prompt, parse_current_context
from rolisz_bot.mlx_data import fit_chat_messages
from rolisz_bot.review_app import build_review_app_data, generated_option
from rolisz_bot.whatsapp import build_sessions, parse_whatsapp_file


class WhatsAppParserTests(unittest.TestCase):
    def parse(self, text: str):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "friend_chat.txt"
            path.write_text(text, encoding="utf-8")
            return parse_whatsapp_file(path)

    def test_parses_multiline_and_strips_media_suffix(self):
        parsed = self.parse(
            "[01.12.2023, 08:55:23] Friend: First line\n"
            "second line\n"
            "\u200e[01.12.2023, 08:56:00] Roland Szabo: Nice photo \u200eimage omitted\n"
            "[01.12.2023, 08:57:00] Friend: image omitted\n"
        )
        self.assertEqual(len(parsed.messages), 2)
        self.assertEqual(parsed.messages[0].text, "First line\nsecond line")
        self.assertEqual(parsed.messages[1].text, "Nice photo")

    def test_system_events_are_not_messages(self):
        parsed = self.parse(
            "[01.12.2023, 08:55:23] Messages and calls are end-to-end encrypted.\n"
            "[01.12.2023, 08:56:00] Roland Szabo: Hey\n"
        )
        self.assertEqual(parsed.system_events, 1)
        self.assertEqual(len(parsed.messages), 1)

    def test_parses_ios_export_with_narrow_no_break_space(self):
        parsed = self.parse(
            "9/8/19, 6:20\u202fPM - Messages and calls are end-to-end encrypted.\n"
            "11/15/19, 2:38\u202fPM - Roland Szabo: Hey brother\n"
            "11/15/19, 2:39\u202fPM - Friend: Hi\n"
        )
        self.assertEqual(parsed.system_events, 1)
        self.assertEqual([item.sender for item in parsed.messages], ["Roland Szabo", "Friend"])
        self.assertEqual(parsed.messages[0].timestamp.isoformat(), "2019-11-15T14:38:00")

    def test_discovers_nested_exports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "flat.txt").write_text("", encoding="utf-8")
            (root / "nested").mkdir()
            (root / "nested" / "chat.txt").write_text("", encoding="utf-8")
            self.assertEqual(
                [path.relative_to(root).as_posix() for path in discover_input_paths(root)],
                ["flat.txt", "nested/chat.txt"],
            )

    def test_whatsapp_export_name_becomes_conversation_name(self):
        self.assertEqual(
            conversation_name(Path("WhatsApp Chat with Family A.txt")),
            "family_a",
        )

    def test_mlx_fitting_drops_old_context_but_keeps_full_reply(self):
        class CharacterTokenizer:
            def apply_chat_template(self, messages, return_dict=False):
                del return_dict
                return list(range(sum(len(item["content"]) + 2 for item in messages)))

        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "old message"},
            {"role": "assistant", "content": "old reply"},
            {"role": "user", "content": "latest incoming message"},
            {"role": "assistant", "content": "target reply"},
        ]
        fitted = fit_chat_messages(messages, CharacterTokenizer(), 55)
        self.assertIsNotNone(fitted)
        assert fitted is not None
        self.assertEqual(fitted[-1], {"role": "assistant", "content": "target reply"})
        self.assertNotIn("old message", [item["content"] for item in fitted])
        self.assertLessEqual(
            len(CharacterTokenizer().apply_chat_template(fitted)),
            55,
        )

    def test_mlx_fitting_accepts_base_chat_without_system_message(self):
        class CharacterTokenizer:
            def apply_chat_template(self, messages, return_dict=False):
                del return_dict
                return list(range(sum(len(item["content"]) + 2 for item in messages)))

        messages = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "szia"},
        ]
        self.assertEqual(
            fit_chat_messages(messages, CharacterTokenizer(), 32),
            messages,
        )

    def test_fixed_eval_selects_one_long_context_from_each_time_half(self):
        records = [
            {"id": "early-short", "target_at": "2026-01-01", "context": [{}]},
            {"id": "early-long", "target_at": "2026-01-02", "context": [{}, {}, {}]},
            {"id": "late-long", "target_at": "2026-01-03", "context": [{}, {}]},
            {"id": "late-short", "target_at": "2026-01-04", "context": [{}]},
        ]
        self.assertEqual(
            [item["id"] for item in _select_two(records)],
            ["early-long", "late-long"],
        )

    def test_generated_checkpoint_reply_stops_at_chat_control_token(self):
        self.assertEqual(
            clean_generated_reply("szia :)<|im_end|>ignored"),
            "szia :)",
        )

    def test_generated_checkpoint_reply_hides_qwen_thinking_prefix(self):
        self.assertEqual(
            clean_generated_reply("internal reasoning</think>\n\nWhat happened?"),
            "What happened?",
        )

    def test_identical_checkpoint_replies_ignore_case_and_whitespace(self):
        self.assertTrue(replies_are_identical("Ok\nScrie", "  ok   scrie "))
        self.assertFalse(replies_are_identical("Ok", "Aha"))

    def test_call_events_are_not_messages_but_normal_call_text_is(self):
        parsed = self.parse(
            "[01.12.2023, 08:55:23] Friend: \u200eMissed voice call, \u200eClick to call back\n"
            "[01.12.2023, 08:56:00] Roland Szabo: \u200eVoice call, \u200e4 min\n"
            "[01.12.2023, 08:57:00] Roland Szabo: Video call?\n"
        )
        self.assertEqual([message.text for message in parsed.messages], ["Video call?"])
        self.assertEqual(len(parsed.media_events or []), 2)

    def test_session_gap(self):
        parsed = self.parse(
            "[01.12.2023, 08:00:00] Friend: One\n"
            "[01.12.2023, 08:01:00] Roland Szabo: Two\n"
            "[01.12.2023, 20:00:00] Friend: Three\n"
        )
        sessions = build_sessions(parsed.messages, timedelta(hours=6))
        self.assertEqual([len(item) for item in sessions], [2, 1])

    def test_examples_target_only_roland(self):
        parsed = self.parse(
            "[01.12.2023, 08:00:00] Friend: One\n"
            "[01.12.2023, 08:01:00] Roland Szabo: Two\n"
            "[01.12.2023, 08:02:00] Roland Szabo: Three\n"
        )
        examples, _, _ = make_examples(parsed, "Roland Szabo", 6, 6)
        self.assertEqual(len(examples), 1)
        self.assertEqual(examples[0].response, "Two\nThree")
        self.assertEqual(examples[0].context[-1]["content"], "One")
        self.assertEqual(examples[0].context[0]["role"], "user")

    def test_full_context_keeps_rolands_leading_messages(self):
        parsed = self.parse(
            "[01.12.2023, 08:00:00] Roland Szabo: First instruction\n"
            "[01.12.2023, 08:00:05] Friend: Ok\n"
            "[01.12.2023, 08:00:06] Roland Szabo: Second instruction\n"
        )
        examples, _, _ = make_examples(parsed, "Roland Szabo", 6, 6)
        self.assertEqual(
            examples[0].full_context,
            [
                {"role": "assistant", "content": "First instruction"},
                {"role": "user", "content": "Ok"},
            ],
        )
        self.assertEqual(examples[0].response_delay_seconds, 1)

    def test_media_dependent_examples_are_flagged(self):
        parsed = self.parse(
            "[01.12.2023, 08:00:00] Friend: Look at this\n"
            "[01.12.2023, 08:00:01] Friend: image omitted\n"
            "[01.12.2023, 08:00:02] Roland Szabo: That looks great\n"
        )
        examples, _, _ = make_examples(parsed, "Roland Szabo", 6, 6)
        self.assertTrue(examples[0].media_in_context)
        record = examples[0].to_record()
        record["split"] = "validation"
        self.assertEqual(select_validation_records([record], 1), [])

    def test_validation_split_keeps_sessions_together(self):
        parsed = self.parse(
            "[01.12.2023, 08:00:00] Friend: One\n"
            "[01.12.2023, 08:01:00] Roland Szabo: Two\n"
            "[02.12.2023, 20:00:00] Friend: Three\n"
            "[02.12.2023, 20:01:00] Roland Szabo: Four\n"
        )
        examples, _, _ = make_examples(parsed, "Roland Szabo", 6, 6)
        assign_chronological_splits(examples, 0.5)
        self.assertEqual([item.split for item in examples], ["train", "validation"])

    def test_three_way_split_orders_complete_sessions(self):
        messages = []
        for day in range(1, 11):
            messages.extend(
                [
                    f"[{day:02d}.12.2023, 08:00:00] Friend: Prompt {day}\n",
                    f"[{day:02d}.12.2023, 08:01:00] Roland Szabo: Reply {day}\n",
                ]
            )
        parsed = self.parse("".join(messages))
        examples, _, _ = make_examples(parsed, "Roland Szabo", 6, 6)
        assign_chronological_splits(examples, 0.2, 0.2)
        self.assertEqual(
            [item.split for item in examples],
            ["train"] * 6 + ["validation"] * 2 + ["test"] * 2,
        )

    def test_dominance_cap_uses_second_largest_conversation(self):
        def example(conversation: str, index: int) -> Example:
            return Example(
                id=f"{conversation}-{index}",
                conversation=conversation,
                source=f"{conversation}.txt",
                source_line=index,
                session_started_at=f"2024-01-{index + 1:02d}T00:00:00",
                target_at=f"2024-01-{index + 1:02d}T00:01:00",
                context=[{"role": "user", "content": "hi"}],
                full_context=[{"role": "user", "content": "hi"}],
                response="hello",
                response_delay_seconds=60,
                media_in_context=False,
            )

        examples = (
            [example("large", index) for index in range(10)]
            + [example("medium", index) for index in range(4)]
            + [example("small", index) for index in range(2)]
        )
        capped = dominance_capped_training_set(examples)
        counts = {
            name: sum(item.conversation == name for item in capped)
            for name in ("large", "medium", "small")
        }
        self.assertEqual(counts, {"large": 4, "medium": 4, "small": 2})
        self.assertEqual(
            {item.source_line for item in capped if item.conversation == "large"},
            {0, 3, 6, 9},
        )

    def test_validation_sampling_is_stratified(self):
        records = []
        for conversation in ("one", "two"):
            for index in range(6):
                records.append(
                    {
                        "id": f"{conversation}-{index}",
                        "conversation": conversation,
                        "split": "validation",
                        "target_at": f"2024-01-{index + 1:02d}",
                        "context": [{"role": "user", "content": "A useful prompt"}],
                        "full_context": [
                            {"role": "assistant", "content": "Earlier context"},
                            {"role": "user", "content": "A useful prompt"},
                        ],
                        "response": "A useful response",
                        "response_delay_seconds": 10,
                        "media_in_context": False,
                    }
                )
        selected = select_validation_records(records, per_conversation=3)
        self.assertEqual(len(selected), 6)
        self.assertEqual(
            {name: sum(item["conversation"] == name for item in selected) for name in ("one", "two")},
            {"one": 3, "two": 3},
        )

    def test_eval_case_uses_only_training_for_retrieval(self):
        training = {
            "id": "train",
            "conversation": "friend",
            "split": "train",
            "context": [{"role": "user", "content": "hello there"}],
            "full_context": [
                {"role": "assistant", "content": "Earlier context"},
                {"role": "user", "content": "hello there"},
            ],
            "response": "hey",
        }
        validation = {
            "id": "validation",
            "conversation": "friend",
            "split": "validation",
            "context": [{"role": "user", "content": "hello again"}],
            "full_context": [
                {"role": "assistant", "content": "Earlier context"},
                {"role": "user", "content": "hello again"},
            ],
            "response": "yo",
        }
        cases = build_eval_cases([training, validation], [validation], 1)
        self.assertEqual(cases[0].retrieved_ids, ["train"])
        self.assertNotIn("yo", [item["content"] for item in cases[0].model_input])

    def test_interactive_prompt_filters_conversation_and_builds_few_shot_messages(self):
        historical_context = [
            {
                "role": "assistant" if index % 2 else "user",
                "content": f"historical message {index + 1}",
            }
            for index in range(12)
        ]
        records = [
            {
                "id": "friend-1",
                "conversation": "friend",
                "context": [{"role": "user", "content": "Want coffee tomorrow?"}],
                "full_context": historical_context,
                "response": "yes",
                "target_at": "2026-01-01T10:00:00",
            },
            {
                "id": "other-1",
                "conversation": "other",
                "context": [{"role": "user", "content": "Want coffee tomorrow?"}],
                "response": "not this one",
                "target_at": "2026-01-01T10:00:00",
            },
        ]
        current = "\n".join(
            f"{'Roland' if index % 2 else 'Friend'}: current message {index + 1}"
            for index in range(12)
        )
        payload = build_interactive_prompt(records, current, "friend", 5)
        self.assertIn(
            "do not add diacritics where Roland would omit them",
            payload["messages"][0]["content"],
        )
        self.assertEqual([item["id"] for item in payload["retrieved"]], ["friend-1"])
        self.assertEqual(payload["retrieved"][0]["contextMessageCount"], 12)
        self.assertIn("FEW-SHOT EXAMPLE 1 OF 1", payload["messages"][1]["content"])
        self.assertIn("Friend (other person): historical message 1", payload["messages"][1]["content"])
        self.assertIn("Roland (you): historical message 2", payload["messages"][1]["content"])
        self.assertIn("Roland (you): yes\n</historical_transcript>", payload["messages"][1]["content"])
        self.assertNotIn("The next assistant message", payload["messages"][1]["content"])
        self.assertEqual([item["role"] for item in payload["messages"]], ["system", "user", "user"])
        self.assertIn("CURRENT CONVERSATION — REPLY TO THIS ONLY", payload["messages"][-1]["content"])
        self.assertIn("Friend (other person): current message 11", payload["messages"][-1]["content"])
        self.assertIn("Roland (you): current message 12", payload["messages"][-1]["content"])
        self.assertEqual(payload["currentMessageCount"], 12)

    def test_current_context_parser_labels_speakers_and_keeps_latest_twenty(self):
        transcript = "\n".join(
            f"{'Roland' if index % 2 else 'Family A'}: message {index + 1}"
            for index in range(22)
        )
        parsed = parse_current_context(transcript, "family_a")
        self.assertEqual(len(parsed), 20)
        self.assertEqual(parsed[0], {"role": "user", "content": "message 3"})
        self.assertEqual(parsed[-1], {"role": "assistant", "content": "message 22"})

    def test_unlabelled_current_context_is_one_other_person_message(self):
        self.assertEqual(
            parse_current_context("hello\nare you there?", "friend"),
            [{"role": "user", "content": "hello\nare you there?"}],
        )

    def test_interactive_generation_uses_store_false(self):
        handler = object.__new__(ReviewAppHandler)
        handler.model = "gpt-6-luna"
        handler.reasoning_effort = "low"
        response = SimpleNamespace(
            output_text="sample reply",
            usage=SimpleNamespace(input_tokens=12, output_tokens=3),
        )
        create = Mock(return_value=response)
        client = Mock(responses=SimpleNamespace(create=create))
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}), patch(
            "rolisz_bot.cli.OpenAI", return_value=client
        ):
            result = handler._generate(
                {
                    "messages": [
                        {"role": "system", "content": "system"},
                        {"role": "user", "content": "hello"},
                    ]
                }
            )
        self.assertEqual(result["reply"], "sample reply")
        self.assertFalse(create.call_args.kwargs["store"])
        self.assertEqual(create.call_args.kwargs["input"], [{"role": "user", "content": "hello"}])

    def test_history_sampling_spans_time_windows(self):
        records = []
        for year in range(2022, 2027):
            records.append(
                {
                    "id": f"friend-{year}",
                    "conversation": "friend",
                    "split": "train",
                    "session_started_at": f"{year}-06-01T10:00:00",
                    "target_at": f"{year}-06-01T10:01:00",
                    "full_context": [
                        {"role": "assistant", "content": "Earlier context"},
                        {"role": "user", "content": "A useful prompt"},
                    ],
                    "response": "A useful response",
                    "response_delay_seconds": 10,
                    "media_in_context": False,
                }
            )
        selected = select_across_history_records(records, per_conversation=5)
        self.assertEqual([item["id"] for item in selected], [f"friend-{year}" for year in range(2022, 2027)])

    def test_history_retrieval_excludes_selected_sessions(self):
        selected = {
            "id": "selected",
            "conversation": "friend",
            "split": "train",
            "session_started_at": "2024-01-01T10:00:00",
            "target_at": "2024-01-01T10:01:00",
            "full_context": [
                {"role": "assistant", "content": "Earlier context"},
                {"role": "user", "content": "hello again"},
            ],
            "context": [{"role": "user", "content": "hello again"}],
            "response": "selected reply",
        }
        same_session = {
            **selected,
            "id": "same-session",
            "target_at": "2024-01-01T10:02:00",
            "response": "must stay hidden",
        }
        other_session = {
            **selected,
            "id": "other-session",
            "session_started_at": "2023-01-01T10:00:00",
            "target_at": "2023-01-01T10:01:00",
            "response": "safe example",
        }
        cases = build_eval_cases(
            [selected, same_session, other_session],
            [selected],
            5,
            retrieval_pool="all_except_selected_sessions",
        )
        self.assertEqual(cases[0].retrieved_ids, ["other-session"])

    def test_review_app_randomization_is_deterministic(self):
        self.assertEqual(generated_option("example-id"), generated_option("example-id"))
        self.assertIn(generated_option("another-id"), {"A", "B"})

    def test_build_review_app_data(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "results.jsonl"
            output = Path(directory) / "data.private.js"
            source.write_text(
                '{"id":"case-1","conversation":"friend","context":[],"expected":"real","generated":"model","model":"gpt-6-luna"}\n',
                encoding="utf-8",
            )
            payload = build_review_app_data(source, source, output)
            self.assertEqual(len(payload["modes"]), 2)
            case = payload["modes"][0]["cases"][0]
            self.assertEqual({case["optionA"], case["optionB"]}, {"real", "model"})
            self.assertTrue(output.read_text(encoding="utf-8").startswith("window.REVIEW_DATA = "))


if __name__ == "__main__":
    unittest.main()

