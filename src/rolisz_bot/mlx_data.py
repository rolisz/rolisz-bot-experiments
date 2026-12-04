from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any


def _token_count(tokenizer: Any, messages: list[dict[str, str]]) -> int:
    return len(tokenizer.apply_chat_template(messages, return_dict=False))


def fit_chat_messages(
    messages: list[dict[str, str]], tokenizer: Any, max_seq_length: int
) -> list[dict[str, str]] | None:
    """Keep the reply intact and remove oldest context until the sample fits."""
    fitted = deepcopy(messages)
    if len(fitted) < 2 or fitted[-1].get("role") != "assistant":
        return None

    has_system = fitted[0].get("role") == "system"
    minimum_messages = 3 if has_system else 2
    while (
        len(fitted) > minimum_messages
        and _token_count(tokenizer, fitted) > max_seq_length
    ):
        # Preserve an optional system message, the latest context turn, and target.
        fitted.pop(1 if has_system else 0)
    if _token_count(tokenizer, fitted) <= max_seq_length:
        return fitted

    # A pasted article or long URL can make even the last incoming message too
    # large. Keep its most recent suffix; never truncate the target reply.
    context_index = 1 if has_system else 0
    content = fitted[context_index].get("content", "")
    low, high = 0, len(content)
    best: list[dict[str, str]] | None = None
    while low <= high:
        keep = (low + high) // 2
        candidate = deepcopy(fitted)
        candidate[context_index]["content"] = content[-keep:] if keep else ""
        if _token_count(tokenizer, candidate) <= max_seq_length:
            best = candidate
            low = keep + 1
        else:
            high = keep - 1
    return best


def prepare_mlx_data(
    source_dir: Path,
    output_dir: Path,
    tokenizer_path: str,
    max_seq_length: int,
    include_system_prompt: bool = False,
) -> dict[str, dict[str, int]]:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - exercised by the CLI environment
        raise RuntimeError("Install training dependencies with: uv sync --extra training") from exc

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    sources = {
        "train": source_dir / "train_capped.jsonl",
        "valid": source_dir / "valid.jsonl",
        "test": source_dir / "test.jsonl",
    }
    report: dict[str, dict[str, int]] = {}
    for split, source_path in sources.items():
        kept: list[dict[str, object]] = []
        trimmed = 0
        skipped = 0
        with source_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                messages = record.get("messages", [])
                if not isinstance(messages, list):
                    skipped += 1
                    continue
                if (
                    not include_system_prompt
                    and messages
                    and isinstance(messages[0], dict)
                    and messages[0].get("role") == "system"
                ):
                    messages = messages[1:]
                original_count = _token_count(tokenizer, messages)
                fitted = fit_chat_messages(messages, tokenizer, max_seq_length)
                if fitted is None:
                    skipped += 1
                    continue
                trimmed += int(original_count > max_seq_length)
                kept.append({"messages": fitted})
        with (output_dir / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for record in kept:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        report[split] = {"kept": len(kept), "trimmed": trimmed, "skipped": skipped}
    return report
