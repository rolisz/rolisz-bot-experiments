from __future__ import annotations

import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from .evaluation import EvalCase, _run_case, load_records, write_evaluation_report
from .life_context import LifeTimeline, build_life_context
from .retrieval import build_prompt, context_text, retrieve


def build_fixed_cases(
    cases: list[dict[str, object]],
    examples: list[dict[str, object]],
    retrieval_examples: int,
    timeline: LifeTimeline | None,
    window_hours: float = 72,
) -> list[EvalCase]:
    """Fixed final-test cases with same-chat few-shots and, optionally, life context.

    Few-shot examples come only from the train split, which is strictly older than
    every final-test session.
    """
    by_id = {str(record.get("id")): record for record in examples}
    train_by_conversation: dict[str, list[dict[str, object]]] = defaultdict(list)
    for record in examples:
        if record.get("split") == "train":
            train_by_conversation[str(record.get("conversation"))].append(record)

    built: list[EvalCase] = []
    for case in cases:
        identifier = str(case["id"])
        source = by_id.get(identifier)
        if source is None:
            raise ValueError(f"Fixed case {identifier} is missing from the examples file.")
        conversation = str(case["conversation"])
        record: dict[str, object] = {
            **case,
            "response": case["expected"],
            "session_started_at": source.get("session_started_at"),
        }
        matches = retrieve(
            train_by_conversation.get(conversation, []),
            query=context_text(record),
            limit=retrieval_examples,
        )
        messages = build_prompt(
            matches,
            "",
            current_context=list(case["context"]),  # type: ignore[arg-type]
            conversation=conversation,
        )[1:]  # the system prompt is sent as instructions
        if timeline is not None:
            life_context, message_count = build_life_context(
                timeline,
                conversation,
                datetime.fromisoformat(str(case["target_at"])),
                datetime.fromisoformat(str(source.get("session_started_at"))),
                window_hours=window_hours,
            )
            messages.insert(len(messages) - 1, {"role": "user", "content": life_context})
            record["life_context"] = life_context
            record["life_context_messages"] = message_count
        built.append(
            EvalCase(
                record=record,
                model_input=messages,
                retrieved_ids=[str(match.record.get("id", "")) for match in matches],
            )
        )
    return built


def run_fixed_context_evaluation(
    cases_path: Path,
    examples_path: Path,
    input_paths: list[Path],
    output_dir: Path,
    env_file: Path,
    model: str,
    reasoning_effort: str,
    retrieval_examples: int,
    max_output_tokens: int,
    workers: int,
    self_name: str = "Roland Szabo",
    window_hours: float = 72,
    artifact_stem: str = "luna_fixed",
) -> dict[str, Path]:
    load_dotenv(env_file)
    cases = load_records(cases_path)
    examples = load_records(examples_path)
    timeline = LifeTimeline.from_exports(input_paths, self_name)
    arms = {
        f"{artifact_stem}_nocontext": build_fixed_cases(
            cases, examples, retrieval_examples, timeline=None
        ),
        f"{artifact_stem}_lifecontext": build_fixed_cases(
            cases, examples, retrieval_examples, timeline=timeline, window_hours=window_hours
        ),
    }
    client = OpenAI(timeout=90.0, max_retries=3)
    output_dir.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, Path] = {}
    for stem, arm_cases in arms.items():
        results: list[dict[str, object]] = []
        errors: list[dict[str, str]] = []
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    _run_case, client, case, model, reasoning_effort, max_output_tokens
                ): case
                for case in arm_cases
            }
            for completed, future in enumerate(as_completed(futures), start=1):
                case = futures[future]
                try:
                    result = future.result()
                except Exception as exc:  # reported without private prompt text
                    errors.append({"id": str(case.record.get("id", "")), "error": str(exc)})
                else:
                    for key in ("life_context", "life_context_messages"):
                        if key in case.record:
                            result[key] = case.record[key]
                    results.append(result)
                print(f"{stem}: completed {completed}/{len(arm_cases)}", flush=True)

        results.sort(key=lambda item: (str(item.get("conversation")), str(item.get("target_at"))))
        results_path = output_dir / f"{stem}.jsonl"
        with results_path.open("w", encoding="utf-8") as handle:
            for result in results:
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
        errors_path = output_dir / f"{stem}_errors.jsonl"
        if errors:
            with errors_path.open("w", encoding="utf-8") as handle:
                for error in errors:
                    handle.write(json.dumps(error, ensure_ascii=False) + "\n")
        else:
            errors_path.unlink(missing_ok=True)
        write_evaluation_report(
            results=results,
            errors=errors,
            output_dir=output_dir,
            requested=len(arm_cases),
            model=model,
            reasoning_effort=reasoning_effort,
            retrieval_examples=retrieval_examples,
            sampling_mode=f"fixed final-test cases ({stem.rsplit('_', 1)[-1]})",
            artifact_stem=stem,
        )
        outputs[stem] = results_path
    return outputs


def run_luna_on_cases(
    cases_path: Path,
    examples_path: Path,
    output_path: Path,
    env_file: Path,
    model: str,
    reasoning_effort: str,
    retrieval_examples: int,
    max_output_tokens: int,
    workers: int,
) -> int:
    """Luna replies (same-chat few-shots, no life context) for an arbitrary case file."""
    load_dotenv(env_file)
    cases = load_records(cases_path)
    eval_cases = build_fixed_cases(cases, load_records(examples_path), retrieval_examples, timeline=None)
    client = OpenAI(timeout=90.0, max_retries=3)
    results: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_run_case, client, case, model, reasoning_effort, max_output_tokens): case
            for case in eval_cases
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            results.append(future.result())
            print(f"Luna: completed {completed}/{len(eval_cases)}", flush=True)
    results.sort(key=lambda item: (str(item.get("conversation")), str(item.get("target_at"))))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
    return len(results)
