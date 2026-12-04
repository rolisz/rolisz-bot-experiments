import tempfile
import unittest
from pathlib import Path

from rolisz_bot.v3_pipeline import prepare_v3_corpus


class PublicPreparationTests(unittest.TestCase):
    def test_conversation_exclusions_are_explicit_and_context_crosses_sessions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            chats = root / "chats"
            chats.mkdir()
            for name in ("friend_one", "friend_two"):
                (chats / f"{name}.txt").write_text(
                    "[01.01.2026, 12:00:00] Friend: Want to go for a walk?\n"
                    "[01.01.2026, 12:01:00] Roland Szabo: After lunch works.\n"
                    "[02.01.2026, 12:00:00] Friend: Same time tomorrow?\n"
                    "[02.01.2026, 12:01:00] Roland Szabo: Yes, at one.\n")
            report = prepare_v3_corpus(input_dir=chats, output_dir=root / "all",
                                      rating_cases_path=root / "absent.jsonl", train_target_count=2, valid_target_count=1)
            self.assertEqual(report["excluded_conversations"], [])
            report = prepare_v3_corpus(input_dir=chats, output_dir=root / "selected",
                                      rating_cases_path=root / "absent.jsonl", excluded_conversations=("friend_two",),
                                      train_target_count=2, valid_target_count=1)
            self.assertEqual(report["excluded_conversations"], ["friend_two"])
            import json
            rows = [json.loads(line) for line in (root / "selected/all_examples.jsonl").read_text().splitlines()]
            self.assertEqual({r["conversation"] for r in rows}, {"friend_one"})
            self.assertEqual(len(rows[-1]["context"]), 3)
