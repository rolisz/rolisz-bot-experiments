from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from .mlx_data import _token_count, fit_chat_messages
from .retrieval import conversation_label


SELF_NAME = "Roland Szabo"


def chat_header(conversation: str, target_at: str) -> str:
    """Who Roland is talking to and when; known at reply time in real use."""
    moment = datetime.fromisoformat(target_at)
    return (
        f"WhatsApp chat between {SELF_NAME} and {conversation_label(conversation)}.\n"
        f"{moment:%A %Y-%m-%d %H:%M}"
    )


def v2_messages(record: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": chat_header(record["conversation"], record["target_at"])},
        *record["context"],
        {"role": "assistant", "content": record["response"]},
    ]


def _evenly_spaced(items: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    ordered = sorted(items, key=lambda item: str(item["target_at"]))
    if len(ordered) <= count:
        return ordered
    if count == 1:
        return [ordered[len(ordered) // 2]]
    indexes = {round(position * (len(ordered) - 1) / (count - 1)) for position in range(count)}
    return [ordered[index] for index in sorted(indexes)]


def reply_key(response: str) -> str:
    return " ".join(response.split()).casefold()


def select_v2_training(
    records: list[dict[str, Any]],
    max_delay_seconds: float = 3_600,
    max_response_chars: int = 500,
    dominance_ratio: float = 2.0,
    identical_reply_cap: int = 100,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Filter and rebalance the train split; every cap is evenly spaced in time."""
    train = [record for record in records if record.get("split") == "train"]
    stats = {"train_examples": len(train)}

    kept = [
        record
        for record in train
        if float(record.get("response_delay_seconds", 0)) <= max_delay_seconds
        and len(str(record["response"])) <= max_response_chars
        and record.get("context")
    ]
    stats["after_delay_and_length_filter"] = len(kept)

    by_conversation: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in kept:
        by_conversation[str(record["conversation"])].append(record)
    sizes = sorted((len(items) for items in by_conversation.values()), reverse=True)
    cap = int(sizes[1] * dominance_ratio) if len(sizes) > 1 else sizes[0]
    kept = [
        record
        for items in by_conversation.values()
        for record in _evenly_spaced(items, cap)
    ]
    stats["conversation_cap"] = cap
    stats["after_conversation_cap"] = len(kept)

    by_reply: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in kept:
        by_reply[reply_key(str(record["response"]))].append(record)
    kept = [
        record
        for items in by_reply.values()
        for record in _evenly_spaced(items, identical_reply_cap)
    ]
    stats["after_identical_reply_cap"] = len(kept)
    kept.sort(key=lambda record: (str(record["target_at"]), str(record["id"])))
    return kept, stats


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def prompt_mask_aligned(messages: list[dict[str, str]], tokenizer: Any) -> bool:
    """mlx-lm masks the prompt by the generation-prompt length; it must be a prefix.

    Gemma 4 12B adds an empty thought block to the generation prompt but not to a
    rendered reply, which silently shifts the loss onto the wrong tokens.
    """
    full = tokenizer.apply_chat_template(messages, return_dict=False)
    prompt = tokenizer.apply_chat_template(
        messages[:-1], add_generation_prompt=True, return_dict=False
    )
    return full[: len(prompt)] == prompt


def _fit_split(
    records: list[dict[str, Any]], tokenizer: Any, max_seq_length: int
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    kept: list[dict[str, Any]] = []
    trimmed = skipped = 0
    for record in records:
        messages = v2_messages(record)
        fitted = fit_chat_messages(messages, tokenizer, max_seq_length)
        if fitted is None:
            skipped += 1
            continue
        trimmed += int(len(fitted) < len(messages))
        if not prompt_mask_aligned(fitted, tokenizer):
            raise ValueError(
                "The chat template renders the reply differently from its generation "
                "prompt, so mlx-lm would mask the wrong tokens. Fix the model's "
                "chat_template.jinja before training."
            )
        kept.append({"messages": fitted})
    return kept, {"kept": len(kept), "trimmed": trimmed, "skipped": skipped}


def prepare_mlx_v2(
    examples_path: Path,
    output_dir: Path,
    tokenizer_path: str,
    max_seq_length: int = 1024,
    max_delay_seconds: float = 3_600,
    dominance_ratio: float = 2.0,
    identical_reply_cap: int = 100,
) -> dict[str, Any]:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Install training dependencies with: uv sync --extra training") from exc

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    records = _load_jsonl(examples_path)
    train, selection = select_v2_training(
        records,
        max_delay_seconds=max_delay_seconds,
        dominance_ratio=dominance_ratio,
        identical_reply_cap=identical_reply_cap,
    )
    splits = {
        "train": train,
        "valid": [record for record in records if record.get("split") == "validation"],
        "test": [record for record in records if record.get("split") == "test"],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"selection": selection}
    for split, split_records in splits.items():
        fitted, counts = _fit_split(split_records, tokenizer, max_seq_length)
        _write_jsonl(output_dir / f"{split}.jsonl", fitted)
        report[split] = counts
    report["train_by_conversation"] = dict(
        Counter(str(record["conversation"]) for record in train).most_common()
    )
    (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def match_fixed_case(
    case: dict[str, Any], candidates: list[dict[str, Any]]
) -> dict[str, Any]:
    """Find the v2 example for a v1 fixed case sent in the same minute.

    A [media] turn can split one of Roland's bursts, so the v2 reply may be a
    prefix of the v1 one; an exact match is preferred.
    """
    expected = str(case["expected"]).strip()
    for record in candidates:
        if str(record["response"]).strip() == expected:
            return record
    for record in candidates:
        if expected.startswith(str(record["response"]).strip()):
            return record
    raise ValueError(f"Fixed case {case['id']} has no matching v2 test example.")


def prepare_fixed_eval_v2(
    v1_cases_path: Path,
    examples_path: Path,
    output_dir: Path,
    tokenizer_path: str,
    max_seq_length: int = 1024,
) -> int:
    """Rebuild the 24 fixed cases in the v2 format, keeping their v1 ids.

    Cases are matched on conversation and reply time, so they stay the same replies
    the earlier models were judged on even though v2 example ids differ.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    by_moment: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in _load_jsonl(examples_path):
        # Media can shift a session boundary, moving a case into validation; it only
        # matters that the model never trained on it.
        if record.get("split") != "train":
            by_moment[(str(record["conversation"]), str(record["target_at"]))].append(record)
    cases: list[dict[str, Any]] = []
    for case in _load_jsonl(v1_cases_path):
        record = match_fixed_case(case, by_moment[(str(case["conversation"]), str(case["target_at"]))])
        fitted = fit_chat_messages(v2_messages(record), tokenizer, max_seq_length)
        if fitted is None:
            raise ValueError(f"Fixed case {case['id']} cannot fit in {max_seq_length} tokens.")
        cases.append(
            {
                "id": case["id"],
                "conversation": case["conversation"],
                "target_at": case["target_at"],
                "system": fitted[0]["content"],
                "context": fitted[1:-1],
                "expected": fitted[-1]["content"],
                "tokens": _token_count(tokenizer, fitted),
            }
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_dir / "cases.jsonl", cases)
    _write_jsonl(
        output_dir / "test.jsonl",
        [{"messages": [{"role": "system", "content": c["system"]}, *c["context"],
                       {"role": "assistant", "content": c["expected"]}]} for c in cases],
    )
    return len(cases)


def select_fresh_cases(
    records: list[dict[str, Any]],
    excluded_moments: set[tuple[str, str]],
    count: int,
    seed: int = 0,
    max_delay_seconds: float = 3_600,
    max_response_chars: int = 500,
) -> list[dict[str, Any]]:
    """A seeded random sample of test-split replies that no review has shown yet.

    It uses the same delay and length filters as training, so generated lengths
    can be compared with the distribution the model learned from.
    """
    import random

    eligible = [
        record
        for record in records
        if record.get("split") == "test"
        and record.get("context")
        and float(record.get("response_delay_seconds", 0)) <= max_delay_seconds
        and len(str(record["response"])) <= max_response_chars
        and (str(record["conversation"]), str(record["target_at"])) not in excluded_moments
    ]
    eligible.sort(key=lambda record: str(record["id"]))
    chosen = random.Random(seed).sample(eligible, min(count, len(eligible)))
    return sorted(chosen, key=lambda record: (str(record["conversation"]), str(record["target_at"])))


def prepare_fresh_eval_v2(
    examples_path: Path,
    exclude_paths: list[Path],
    output_dir: Path,
    tokenizer_path: str,
    count: int = 300,
    seed: int = 0,
    max_seq_length: int = 1024,
) -> int:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    excluded = {
        (str(case["conversation"]), str(case["target_at"]))
        for path in exclude_paths
        for case in _load_jsonl(path)
    }
    cases: list[dict[str, Any]] = []
    for record in select_fresh_cases(_load_jsonl(examples_path), excluded, count, seed):
        fitted = fit_chat_messages(v2_messages(record), tokenizer, max_seq_length)
        if fitted is None:
            continue
        cases.append(
            {
                "id": record["id"],
                "conversation": record["conversation"],
                "target_at": record["target_at"],
                "system": fitted[0]["content"],
                "context": fitted[1:-1],
                "expected": fitted[-1]["content"],
                "tokens": _token_count(tokenizer, fitted),
            }
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_dir / "cases.jsonl", cases)
    return len(cases)
