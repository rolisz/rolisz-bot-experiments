from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from .dataset import SYSTEM_PROMPT
from .mlx_data import fit_chat_messages


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _eligible(record: dict[str, Any]) -> bool:
    context = record.get("context", [])
    response = str(record.get("response", "")).strip()
    return bool(
        record.get("split") == "test"
        and isinstance(context, list)
        and len(context) >= 1
        and 3 <= len(response) <= 300
        and record.get("media_in_context") is not True
        and float(record.get("response_delay_seconds", 0)) <= 20 * 60
    )


def _select_two(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(candidates, key=lambda item: str(item.get("target_at", "")))
    midpoint = max(1, len(ordered) // 2)
    windows = [ordered[:midpoint], ordered[midpoint:]]
    selected: list[dict[str, Any]] = []
    for window in windows:
        if not window:
            continue
        selected.append(
            max(
                window,
                key=lambda item: (
                    len(item.get("context", [])),
                    len("".join(str(m.get("content", "")) for m in item.get("context", []))),
                    str(item.get("id", "")),
                ),
            )
        )
    return selected


def prepare_fixed_eval(
    examples_path: Path,
    output_dir: Path,
    tokenizer_path: str,
    max_seq_length: int = 512,
    include_system_prompt: bool = False,
) -> dict[str, int]:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Install training dependencies with: uv sync --extra training") from exc

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in _load_jsonl(examples_path):
        if _eligible(record):
            grouped[str(record.get("conversation", "unknown"))].append(record)

    selected: list[dict[str, Any]] = []
    for conversation in sorted(grouped):
        choices = _select_two(grouped[conversation])
        if len(choices) != 2:
            raise ValueError(f"Need two eligible final-test cases for {conversation}.")
        selected.extend(choices)

    output_dir.mkdir(parents=True, exist_ok=True)
    cases: list[dict[str, Any]] = []
    test_records: list[dict[str, Any]] = []
    for record in selected:
        messages = [*record["context"], {"role": "assistant", "content": record["response"]}]
        if include_system_prompt:
            messages.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
        fitted = fit_chat_messages(messages, tokenizer, max_seq_length)
        if fitted is None:
            raise ValueError(f"Fixed case {record['id']} cannot fit in {max_seq_length} tokens.")
        visible_context = fitted[1:-1] if include_system_prompt else fitted[:-1]
        cases.append(
            {
                "id": record["id"],
                "conversation": record["conversation"],
                "target_at": record["target_at"],
                "context": visible_context,
                "expected": fitted[-1]["content"],
            }
        )
        test_records.append({"messages": fitted})

    for filename, records in (("cases.jsonl", cases), ("test.jsonl", test_records)):
        with (output_dir / filename).open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {"cases": len(cases), "conversations": len(grouped)}
