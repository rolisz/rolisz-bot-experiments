from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def chat_quotas(available: dict[str, int], count: int, minimum: int = 3) -> dict[str, int]:
    """Every chat gets up to `minimum` cases; the rest is split by size (largest remainder).

    Plain random sampling would give Friend A almost half of a small review set.
    """
    quotas = {chat: min(minimum, size) for chat, size in available.items()}
    remaining = count - sum(quotas.values())
    spare = {chat: size - quotas[chat] for chat, size in available.items()}
    total_spare = sum(spare.values())
    if remaining <= 0 or total_spare == 0:
        return quotas
    shares = {chat: remaining * size / total_spare for chat, size in spare.items()}
    for chat, share in shares.items():
        quotas[chat] += min(spare[chat], int(share))
    leftover = count - sum(quotas.values())
    for chat in sorted(shares, key=lambda c: shares[c] - int(shares[c]), reverse=True):
        if leftover <= 0:
            break
        if quotas[chat] < available[chat]:
            quotas[chat] += 1
            leftover -= 1
    return quotas


def select_rating_cases(
    cases: list[dict[str, Any]], count: int, seed: int = 0, minimum: int = 3
) -> list[dict[str, Any]]:
    by_chat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        by_chat[str(case["conversation"])].append(case)
    quotas = chat_quotas({chat: len(items) for chat, items in by_chat.items()}, count, minimum)
    rng = random.Random(seed)
    chosen: list[dict[str, Any]] = []
    for chat in sorted(by_chat):
        items = sorted(by_chat[chat], key=lambda case: str(case["id"]))
        chosen.extend(rng.sample(items, quotas[chat]))
    return sorted(chosen, key=lambda case: (str(case["conversation"]), str(case["target_at"])))


def _shuffled_sources(identifier: str, sources: list[str], seed: str) -> list[str]:
    digest = hashlib.sha256(f"{seed}:{identifier}".encode("utf-8")).hexdigest()
    order = list(sources)
    random.Random(int(digest[:16], 16)).shuffle(order)
    return order


def build_rating_set(
    cases_path: Path,
    replies: dict[str, Path],
    output_path: Path,
    set_id: str,
    title: str,
) -> dict[str, Any]:
    """Blind multi-reply rating data: each case shows Roland's real reply among model replies.

    Reply order is shuffled per case; source names only live in the data file, which
    the page does not reveal until the set is finished.
    """
    cases = _load_jsonl(cases_path)
    generated: dict[str, dict[str, str]] = {}
    for source, path in replies.items():
        generated[source] = {
            str(row["id"]): str(row["generated"]).strip() for row in _load_jsonl(path)
        }
    sources = ["human", *replies]
    items: list[dict[str, Any]] = []
    for case in cases:
        identifier = str(case["id"])
        texts = {"human": str(case["expected"]).strip()}
        for source in replies:
            if identifier not in generated[source]:
                raise ValueError(f"{source} has no reply for case {identifier}.")
            texts[source] = generated[source][identifier]
        items.append(
            {
                "id": identifier,
                "conversation": case["conversation"],
                "targetAt": case["target_at"],
                "header": case.get("system", ""),
                "context": case["context"],
                "replies": [
                    {"source": source, "text": texts[source]}
                    for source in _shuffled_sources(identifier, sources, set_id)
                ],
            }
        )
    payload = {"setId": set_id, "title": title, "sources": sources, "cases": items}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "window.RATING_DATA = " + json.dumps(payload, ensure_ascii=False) + ";\n",
        encoding="utf-8",
    )
    return payload
