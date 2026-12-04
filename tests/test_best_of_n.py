from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from rolisz_bot.best_of_n import build_tick_set


class TickSetTests(unittest.TestCase):
    def test_duplicates_merge_but_keep_every_sample_index(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            case = {"id": "c1", "conversation": "family_a", "target_at": "2026-05-01T10:00:00",
                    "system": "WhatsApp chat between Roland Szabo and Family A.\nFriday", "context": [],
                    "expected": "real"}
            (root / "cases.jsonl").write_text(json.dumps(case) + "\n")
            texts = ["Yup", "yup ", "Mersi", "Yup"]
            samples = [{"text": text, "temperature": 1.0, "logprob": -1.0, "tokens": 2} for text in texts]
            (root / "samples.jsonl").write_text(json.dumps({"id": "c1", "samples": samples}) + "\n")
            payload = build_tick_set(root / "cases.jsonl", root / "samples.jsonl", root / "t.js", "t")
            written = (root / "t.js").read_text()
        replies = payload["cases"][0]["replies"]
        self.assertEqual(len(replies), 2)
        by_text = {reply["text"]: reply["samples"] for reply in replies}
        self.assertEqual(by_text["Yup"], [0, 1, 3])
        self.assertEqual(by_text["Mersi"], [2])
        self.assertTrue(written.startswith("window.TICK_DATA = "))

    def test_missing_samples_fail_loudly(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "cases.jsonl").write_text(json.dumps({"id": "c1", "conversation": "family_a",
                                                          "target_at": "x", "context": []}) + "\n")
            (root / "samples.jsonl").write_text("")
            with self.assertRaises(ValueError):
                build_tick_set(root / "cases.jsonl", root / "samples.jsonl", root / "t.js", "t")


if __name__ == "__main__":
    unittest.main()
