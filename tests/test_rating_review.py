from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path

from rolisz_bot.cli import ReviewAppHandler
from rolisz_bot.rating_review import build_rating_set, chat_quotas, select_rating_cases


class RatingSetTests(unittest.TestCase):
    def test_quotas_give_small_chats_a_minimum_and_split_the_rest_by_size(self):
        quotas = chat_quotas({"friend_a": 134, "family_a": 49, "friend_c": 3, "friend_d": 2}, count=20)
        self.assertEqual(sum(quotas.values()), 20)
        self.assertEqual(quotas["friend_c"], 3)
        self.assertEqual(quotas["friend_d"], 2)
        self.assertGreater(quotas["friend_a"], quotas["family_a"])

    def test_selection_is_deterministic_and_respects_quotas(self):
        cases = [
            {"id": f"{chat}-{i}", "conversation": chat, "target_at": f"2026-05-{i + 1:02d}T10:00:00"}
            for chat, size in (("friend_a", 20), ("family_a", 5))
            for i in range(size)
        ]
        first = select_rating_cases(cases, count=10, seed=3)
        self.assertEqual(first, select_rating_cases(cases, count=10, seed=3))
        self.assertEqual(len(first), 10)
        self.assertEqual(sum(case["conversation"] == "family_a" for case in first), 3)

    def test_build_mixes_the_real_reply_in_with_every_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cases = [
                {"id": f"c{i}", "conversation": "family_b", "target_at": "2026-05-01T10:00:00",
                 "system": "WhatsApp chat between Roland Szabo and Family B.\nFriday", "context": [],
                 "expected": f"real {i}"}
                for i in range(12)
            ]
            (root / "cases.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cases))
            for source in ("a", "b"):
                (root / f"{source}.jsonl").write_text(
                    "".join(json.dumps({"id": c["id"], "generated": f"{source} {c['id']}"}) + "\n" for c in cases)
                )
            payload = build_rating_set(
                root / "cases.jsonl",
                {"a": root / "a.jsonl", "b": root / "b.jsonl"},
                root / "rating.private.js",
                set_id="test",
                title="t",
            )
        first = payload["cases"][0]
        self.assertEqual(sorted(reply["source"] for reply in first["replies"]), ["a", "b", "human"])
        self.assertEqual(
            {reply["source"]: reply["text"] for reply in first["replies"]}["human"], "real 0"
        )
        orders = {tuple(r["source"] for r in case["replies"]) for case in payload["cases"]}
        self.assertGreater(len(orders), 1, "reply order should be shuffled per case")


class RatingEndpointTests(unittest.TestCase):
    def test_ratings_round_trip_through_the_server(self):
        with tempfile.TemporaryDirectory() as directory:
            ReviewAppHandler.ratings_dir = Path(directory) / "reviews"
            handler = partial(
                ReviewAppHandler,
                directory=directory,
                training_records=[],
                model="m",
                reasoning_effort="low",
                retrieval_examples=5,
            )
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{server.server_port}/api/ratings"
            try:
                body = json.dumps({"setId": "rating_v1", "ratings": {"c1": {"human": "send"}}, "notes": {}})
                request = urllib.request.Request(
                    base, data=body.encode(), headers={"Content-Type": "application/json"}
                )
                self.assertTrue(json.load(urllib.request.urlopen(request))["saved"])
                saved = json.load(urllib.request.urlopen(f"{base}?setId=rating_v1"))
                self.assertEqual(saved["ratings"], {"c1": {"human": "send"}})
                with self.assertRaises(urllib.error.HTTPError) as caught:
                    urllib.request.urlopen(f"{base}?setId=../etc")
                self.assertEqual(caught.exception.code, 400)
            finally:
                server.shutdown()
                server.server_close()
                ReviewAppHandler.ratings_dir = Path("artifacts/reviews")


if __name__ == "__main__":
    unittest.main()
