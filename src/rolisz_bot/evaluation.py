from __future__ import annotations

import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from statistics import median
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from .dataset import SYSTEM_PROMPT
from .retrieval import context_text, retrieve
from .review_app import generated_option


@dataclass(frozen=True)
class EvalCase:
    record: dict[str, object]
    model_input: list[dict[str, str]]
    retrieved_ids: list[str]


def load_records(path: Path) -> list[dict[str, object]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _evenly_spaced(items: list[dict[str, object]], count: int) -> list[dict[str, object]]:
    if len(items) <= count:
        return items
    if count == 1:
        return [items[len(items) // 2]]
    indexes = {
        round(position * (len(items) - 1) / (count - 1))
        for position in range(count)
    }
    return [items[index] for index in sorted(indexes)]


def select_validation_records(
    records: list[dict[str, object]],
    per_conversation: int,
    min_response_chars: int = 3,
    max_response_chars: int = 500,
    max_context_chars: int = 4_000,
    min_context_chars: int = 20,
    max_response_delay_seconds: int = 20 * 60,
) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for record in records:
        response = str(record.get("response", "")).strip()
        context = _record_context(record)
        if record.get("split") != "validation" or not isinstance(context, list):
            continue
        if not min_response_chars <= len(response) <= max_response_chars:
            continue
        context_characters = len(_context_text(context))
        if not min_context_chars <= context_characters <= max_context_chars:
            continue
        if len(context) < 2 or record.get("media_in_context") is True:
            continue
        response_delay = float(record.get("response_delay_seconds", 0))
        if response_delay > max_response_delay_seconds:
            continue
        grouped[str(record.get("conversation", "unknown"))].append(record)

    selected: list[dict[str, object]] = []
    for conversation in sorted(grouped):
        ordered = sorted(grouped[conversation], key=lambda item: str(item.get("target_at", "")))
        selected.extend(_evenly_spaced(ordered, per_conversation))
    return selected


def select_across_history_records(
    records: list[dict[str, object]],
    per_conversation: int,
) -> list[dict[str, object]]:
    """Select one eligible case near the midpoint of each equal time window."""
    all_by_conversation: dict[str, list[dict[str, object]]] = defaultdict(list)
    eligible_by_conversation: dict[str, list[dict[str, object]]] = defaultdict(list)
    for record in records:
        conversation = str(record.get("conversation", "unknown"))
        all_by_conversation[conversation].append(record)
        if _eligible_record(record, require_validation=False):
            eligible_by_conversation[conversation].append(record)

    selected: list[dict[str, object]] = []
    for conversation in sorted(eligible_by_conversation):
        all_records = all_by_conversation[conversation]
        candidates = eligible_by_conversation[conversation]
        start = min(_target_datetime(record) for record in all_records)
        end = max(_target_datetime(record) for record in all_records)
        span_seconds = max(1.0, (end - start).total_seconds())
        used_sessions: set[str] = set()

        for window_index in range(per_conversation):
            window_start = start.timestamp() + span_seconds * window_index / per_conversation
            window_end = start.timestamp() + span_seconds * (window_index + 1) / per_conversation
            midpoint = (window_start + window_end) / 2
            available = [
                record
                for record in candidates
                if str(record.get("session_started_at", "")) not in used_sessions
            ]
            in_window = [
                record
                for record in available
                if window_start <= _target_datetime(record).timestamp() <= window_end
            ]
            pool = in_window or available
            if not pool:
                break
            chosen = min(
                pool,
                key=lambda record: abs(_target_datetime(record).timestamp() - midpoint),
            )
            selected.append(chosen)
            used_sessions.add(str(chosen.get("session_started_at", "")))
    return selected


def _target_datetime(record: dict[str, object]) -> datetime:
    return datetime.fromisoformat(str(record.get("target_at", "")))


def _eligible_record(
    record: dict[str, object],
    require_validation: bool,
    min_response_chars: int = 3,
    max_response_chars: int = 500,
    min_context_chars: int = 20,
    max_context_chars: int = 4_000,
    max_response_delay_seconds: int = 20 * 60,
) -> bool:
    if require_validation and record.get("split") != "validation":
        return False
    response = str(record.get("response", "")).strip()
    context = _record_context(record)
    if not min_response_chars <= len(response) <= max_response_chars:
        return False
    context_characters = len(_context_text(context))
    if not min_context_chars <= context_characters <= max_context_chars:
        return False
    if len(context) < 2 or record.get("media_in_context") is True:
        return False
    return float(record.get("response_delay_seconds", 0)) <= max_response_delay_seconds


def _last_external_message(record: dict[str, object]) -> str:
    context = _record_context(record)
    if not isinstance(context, list):
        return ""
    for message in reversed(context):
        if isinstance(message, dict) and message.get("role") == "user":
            return str(message.get("content", ""))
    return ""


def _record_context(record: dict[str, object]) -> list[dict[str, object]]:
    context = record.get("full_context") or record.get("context", [])
    return context if isinstance(context, list) else []


def _context_text(context: list[dict[str, object]]) -> str:
    return "\n".join(
        str(message.get("content", ""))
        for message in context
        if isinstance(message, dict)
    )


def build_eval_cases(
    records: list[dict[str, object]],
    selected: list[dict[str, object]],
    retrieval_examples: int,
    retrieval_pool: str = "prior_train",
) -> list[EvalCase]:
    training_by_conversation: dict[str, list[dict[str, object]]] = defaultdict(list)
    excluded_sessions = {
        (str(record.get("conversation")), str(record.get("session_started_at")))
        for record in selected
    }
    for record in records:
        conversation = str(record.get("conversation", "unknown"))
        if retrieval_pool == "prior_train" and record.get("split") != "train":
            continue
        if retrieval_pool == "all_except_selected_sessions" and (
            conversation,
            str(record.get("session_started_at")),
        ) in excluded_sessions:
            continue
        training_by_conversation[conversation].append(record)

    cases: list[EvalCase] = []
    for record in selected:
        conversation = str(record.get("conversation", "unknown"))
        query = _context_text(_record_context(record))
        matches = retrieve(
            training_by_conversation.get(conversation, []),
            query=query,
            limit=retrieval_examples,
        )
        model_input: list[dict[str, str]] = []
        for match in reversed(matches):
            exemplar_prompt = _last_external_message(match.record)
            if not exemplar_prompt:
                continue
            model_input.append({"role": "user", "content": exemplar_prompt})
            model_input.append(
                {"role": "assistant", "content": str(match.record.get("response", ""))}
            )
        context = _record_context(record)
        if isinstance(context, list):
            model_input.extend(
                {
                    "role": str(message.get("role", "user")),
                    "content": str(message.get("content", "")),
                }
                for message in context
                if isinstance(message, dict)
            )
        cases.append(
            EvalCase(
                record=record,
                model_input=model_input,
                retrieved_ids=[str(match.record.get("id", "")) for match in matches],
            )
        )
    return cases


def _run_case(
    client: OpenAI,
    case: EvalCase,
    model: str,
    reasoning_effort: str,
    max_output_tokens: int,
) -> dict[str, object]:
    response = client.responses.create(
        model=model,
        instructions=SYSTEM_PROMPT,
        input=case.model_input,  # type: ignore[arg-type]
        reasoning={"effort": reasoning_effort},  # type: ignore[arg-type]
        max_output_tokens=max_output_tokens,
        store=False,
    )
    generated = response.output_text.strip()
    fallback_retry = False
    first_usage = response.usage
    if not generated:
        fallback_retry = True
        response = client.responses.create(
            model=model,
            instructions=SYSTEM_PROMPT,
            input=case.model_input,  # type: ignore[arg-type]
            reasoning={"effort": "none"},
            max_output_tokens=max(512, max_output_tokens),
            store=False,
        )
        generated = response.output_text.strip()
    usage = response.usage
    record = case.record
    return {
        "id": record.get("id"),
        "conversation": record.get("conversation"),
        "target_at": record.get("target_at"),
        "context": _record_context(record),
        "expected": record.get("response"),
        "generated": generated,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "retrieved_ids": case.retrieved_ids,
        "fallback_retry": fallback_retry,
        "usage": {
            "input_tokens": getattr(first_usage, "input_tokens", 0)
            + (getattr(usage, "input_tokens", 0) if fallback_retry else 0),
            "output_tokens": getattr(first_usage, "output_tokens", 0)
            + (getattr(usage, "output_tokens", 0) if fallback_retry else 0),
            "total_tokens": getattr(first_usage, "total_tokens", 0)
            + (getattr(usage, "total_tokens", 0) if fallback_retry else 0),
        },
    }


def run_evaluation(
    data_path: Path,
    output_dir: Path,
    env_file: Path,
    model: str,
    reasoning_effort: str,
    per_conversation: int,
    retrieval_examples: int,
    max_output_tokens: int,
    workers: int,
    sampling_mode: str = "recent",
    artifact_stem: str = "luna_baseline",
) -> tuple[Path, Path, Path]:
    load_dotenv(env_file)
    records = load_records(data_path)
    if sampling_mode == "history":
        selected = select_across_history_records(records, per_conversation)
        retrieval_pool = "all_except_selected_sessions"
    elif sampling_mode == "recent":
        selected = select_validation_records(records, per_conversation)
        retrieval_pool = "prior_train"
    else:
        raise ValueError(f"Unknown sampling mode: {sampling_mode}")
    if not selected:
        raise ValueError("No suitable validation examples were found")
    cases = build_eval_cases(records, selected, retrieval_examples, retrieval_pool)
    client = OpenAI(timeout=90.0, max_retries=3)

    results: list[dict[str, object]] = []
    errors: list[dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                _run_case,
                client,
                case,
                model,
                reasoning_effort,
                max_output_tokens,
            ): case
            for case in cases
        }
        completed = 0
        for future in as_completed(futures):
            case = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:  # surfaced in the local report without private prompt text
                errors.append({"id": str(case.record.get("id", "")), "error": str(exc)})
            completed += 1
            print(f"Completed {completed}/{len(cases)} Luna requests", flush=True)

    results.sort(key=lambda item: (str(item.get("conversation")), str(item.get("target_at"))))
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / f"{artifact_stem}.jsonl"
    with results_path.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")

    errors_path = output_dir / f"{artifact_stem}_errors.jsonl"
    if errors:
        with errors_path.open("w", encoding="utf-8") as handle:
            for error in errors:
                handle.write(json.dumps(error, ensure_ascii=False) + "\n")
    else:
        errors_path.unlink(missing_ok=True)

    review_path, key_path = write_blind_review(results, output_dir, artifact_stem)
    report_path = write_evaluation_report(
        results=results,
        errors=errors,
        output_dir=output_dir,
        requested=len(cases),
        model=model,
        reasoning_effort=reasoning_effort,
        retrieval_examples=retrieval_examples,
        sampling_mode=sampling_mode,
        artifact_stem=artifact_stem,
    )
    return results_path, review_path, report_path


def _indented(text: str) -> str:
    lines = text.splitlines() or [""]
    return "\n".join(f"    {line}" for line in lines)


def write_blind_review(
    results: list[dict[str, object]], output_dir: Path, artifact_stem: str = "luna_baseline"
) -> tuple[Path, Path]:
    review_lines = [
        "# GPT-6 Luna blind style review",
        "",
        "For each case, select the reply that sounds more like something Roland would actually send. Do not open the answer key until finished.",
        "",
    ]
    keys: list[dict[str, str]] = []
    for index, result in enumerate(results, start=1):
        identifier = str(result.get("id", ""))
        expected = str(result.get("expected", ""))
        generated = str(result.get("generated", ""))
        generated_is_a = generated_option(identifier) == "A"
        option_a, option_b = (generated, expected) if generated_is_a else (expected, generated)
        keys.append(
            {
                "id": identifier,
                "generated_option": "A" if generated_is_a else "B",
            }
        )
        review_lines.extend(
            [
                f"## Case {index} — {result.get('conversation', 'unknown')}",
                "",
                "Context:",
                "",
                _indented(context_text(result)),
                "",
                "Option A:",
                "",
                _indented(option_a),
                "",
                "Option B:",
                "",
                _indented(option_b),
                "",
                "- [ ] Prefer A",
                "- [ ] Prefer B",
                "- [ ] Tie / neither",
                "- Notes:",
                "",
            ]
        )

    review_path = output_dir / f"{artifact_stem}_blind_review.md"
    review_path.write_text("\n".join(review_lines), encoding="utf-8")
    key_path = output_dir / f"{artifact_stem}_blind_key.json"
    key_path.write_text(json.dumps(keys, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return review_path, key_path


def write_evaluation_report(
    results: list[dict[str, object]],
    errors: list[dict[str, str]],
    output_dir: Path,
    requested: int,
    model: str,
    reasoning_effort: str,
    retrieval_examples: int,
    sampling_mode: str,
    artifact_stem: str,
) -> Path:
    expected_lengths = [len(str(result.get("expected", ""))) for result in results]
    generated_lengths = [len(str(result.get("generated", ""))) for result in results]
    similarities = [
        SequenceMatcher(
            None,
            str(result.get("expected", "")).casefold(),
            str(result.get("generated", "")).casefold(),
        ).ratio()
        for result in results
    ]
    input_tokens = sum(int(_usage(result).get("input_tokens", 0)) for result in results)
    output_tokens = sum(int(_usage(result).get("output_tokens", 0)) for result in results)
    conversations = sorted({str(result.get("conversation", "unknown")) for result in results})
    exact_matches = sum(
        str(result.get("expected", "")).strip().casefold()
        == str(result.get("generated", "")).strip().casefold()
        for result in results
    )

    lines = [
        "# GPT-6 Luna retrieval baseline",
        "",
        f"- Model: **{model}**",
        f"- Reasoning effort: **{reasoning_effort}**",
        f"- Sampling mode: **{sampling_mode}**",
        f"- Requested cases: **{requested}**",
        f"- Successful cases: **{len(results)}**",
        f"- Failed cases: **{len(errors)}**",
        f"- Conversations represented: **{', '.join(conversations)}**",
        f"- Retrieved examples per case: **{retrieval_examples}**",
        f"- Input tokens: **{input_tokens:,}**",
        f"- Output tokens (including reasoning): **{output_tokens:,}**",
        f"- Median expected reply length: **{median(expected_lengths) if expected_lengths else 0:g} characters**",
        f"- Median generated reply length: **{median(generated_lengths) if generated_lengths else 0:g} characters**",
        f"- Exact text matches: **{exact_matches}**",
        f"- Median character similarity: **{median(similarities) if similarities else 0:.2f}**",
        "",
        "Character similarity is diagnostic only; stylistic quality should be judged using the blind review.",
        "API requests used `store=False`. The result files contain private conversation context and are Git-ignored.",
        "",
    ]
    report_path = output_dir / f"{artifact_stem}_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def _usage(result: dict[str, object]) -> dict[str, Any]:
    usage = result.get("usage", {})
    return usage if isinstance(usage, dict) else {}

