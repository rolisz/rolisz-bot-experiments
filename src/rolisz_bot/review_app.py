from __future__ import annotations

import hashlib
import json
from pathlib import Path


def generated_option(identifier: str) -> str:
    digest = hashlib.sha256(identifier.encode("utf-8")).hexdigest()
    return "A" if int(digest, 16) % 2 == 0 else "B"


def _clean_checkpoint_option(value: object) -> str:
    text = str(value)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text.strip()


def _same_visible_reply(first: str, second: str) -> bool:
    return " ".join(first.split()).casefold() == " ".join(second.split()).casefold()


def _load_cases(
    results_path: Path, position_salt: str = ""
) -> tuple[list[dict[str, object]], str]:
    with results_path.open("r", encoding="utf-8") as handle:
        results = [json.loads(line) for line in handle if line.strip()]

    cases: list[dict[str, object]] = []
    for result in results:
        identifier = str(result.get("id", ""))
        # A salt re-randomizes A/B placement when the same case appears in another mode.
        luna_option = generated_option(f"{position_salt}:{identifier}" if position_salt else identifier)
        expected = str(result.get("expected", ""))
        generated = str(result.get("generated", ""))
        cases.append(
            {
                "id": identifier,
                "conversation": result.get("conversation", "unknown"),
                "targetAt": result.get("target_at", ""),
                "context": result.get("context", []),
                "optionA": generated if luna_option == "A" else expected,
                "optionB": expected if luna_option == "A" else generated,
                "lunaOption": luna_option,
                "sourceA": "luna" if luna_option == "A" else "human",
                "sourceB": "human" if luna_option == "A" else "luna",
            }
        )

    model = str(results[0].get("model", "gpt-6-luna")) if results else "gpt-6-luna"
    return cases, model


def _checkpoint_mode(results_path: Path) -> dict[str, object] | None:
    if not results_path.exists():
        return None
    cases: list[dict[str, object]] = []
    with results_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            case = json.loads(line)
            option_a = _clean_checkpoint_option(case.get("optionA", ""))
            option_b = _clean_checkpoint_option(case.get("optionB", ""))
            if _same_visible_reply(option_a, option_b):
                continue
            case["optionA"] = option_a
            case["optionB"] = option_b
            cases.append(case)
    if not cases:
        return None
    first = cases[0]
    candidate_one = str(first["candidateOne"])
    candidate_two = str(first["candidateTwo"])
    return {
        "id": "checkpoints",
        "label": "Fine-tune checkpoints",
        "description": (
            f"Fixed final-test contexts: {candidate_one} and {candidate_two}, "
            "compared blind with identical sampling seeds; identical replies are omitted."
        ),
        "sourceOne": candidate_one,
        "sourceTwo": candidate_two,
        "sourceLabels": {candidate_one: candidate_one, candidate_two: candidate_two},
        "resultsTitle": "Which checkpoint won?",
        "resultsSummary": "Two fine-tuned Qwen checkpoints compared on untouched test cases.",
        "cases": cases,
    }


def _model_vs_human_mode(
    results_path: Path,
    mode_id: str,
    label: str,
    description: str,
    source: str,
    source_label: str | None = None,
    results_title: str = "",
    results_summary: str = "",
    position_salt: str = "",
) -> dict[str, object] | None:
    if not results_path.exists():
        return None
    cases, model_label = _load_cases(results_path, position_salt)
    cases = [
        case
        for case in cases
        if not _same_visible_reply(str(case["optionA"]), str(case["optionB"]))
    ]
    if not cases:
        return None
    for case in cases:
        case["sourceA"] = source if case["sourceA"] == "luna" else case["sourceA"]
        case["sourceB"] = source if case["sourceB"] == "luna" else case["sourceB"]
    return {
        "id": mode_id,
        "label": label,
        "description": description,
        "sourceOne": source,
        "sourceTwo": "human",
        "sourceLabels": {source: source_label or model_label, "human": "Real Roland"},
        "model": source_label or model_label,
        "resultsTitle": results_title,
        "resultsSummary": results_summary,
        "cases": cases,
    }


def _finetuned_mode(results_path: Path) -> dict[str, object] | None:
    return _model_vs_human_mode(
        results_path,
        mode_id="finetuned",
        label="Fine-tuned Qwen",
        description=(
            "Final post-trained Qwen adapter versus Roland's real reply on fixed, "
            "untouched test cases; exact matches are omitted."
        ),
        source="qwen",
        results_title="Did fine-tuned Qwen sound like Roland?",
        results_summary="The final Qwen adapter compared blind against real replies.",
    )


def _gemma_mode(results_path: Path) -> dict[str, object] | None:
    return _model_vs_human_mode(
        results_path,
        mode_id="gemma",
        label="Fine-tuned Gemma",
        description=(
            "Final Gemma 4 E4B adapter versus Roland's real reply on the same fixed, "
            "untouched test cases used for Qwen."
        ),
        source="gemma",
        results_title="Did fine-tuned Gemma sound like Roland?",
        results_summary="The final Gemma adapter compared blind against real replies.",
        position_salt="gemma",
    )


def _luna_fixed_modes(
    nocontext_path: Path | None, lifecontext_path: Path | None
) -> list[dict[str, object]]:
    modes: list[dict[str, object]] = []
    if nocontext_path is not None:
        mode = _model_vs_human_mode(
            nocontext_path,
            mode_id="luna-fixed",
            label="Luna, chat only",
            description=(
                "The same 24 fixed cases as fine-tuned Qwen: Luna with five same-chat "
                "few-shot examples, versus your real reply."
            ),
            source="luna",
            source_label="Luna (chat only)",
            results_title="Did Luna sound like Roland?",
            results_summary="Luna with retrieval only, on the fixed final-test cases.",
            position_salt="luna-fixed",
        )
        if mode is not None:
            modes.append(mode)
    if lifecontext_path is not None:
        mode = _model_vs_human_mode(
            lifecontext_path,
            mode_id="luna-life",
            label="Luna + life context",
            description=(
                "Same cases and few-shots, plus the time and your other chats from the "
                "72 hours before the reply, versus your real reply."
            ),
            source="luna",
            source_label="Luna (+ life context)",
            results_title="Did life context help Luna sound like Roland?",
            results_summary="Luna with retrieval plus cross-chat life context.",
            position_salt="luna-life",
        )
        if mode is not None:
            modes.append(mode)
    return modes


def build_review_app_data(
    history_results_path: Path,
    recent_results_path: Path,
    output_path: Path,
    checkpoint_results_path: Path | None = None,
    finetuned_results_path: Path | None = None,
    gemma_results_path: Path | None = None,
    luna_fixed_results_path: Path | None = None,
    luna_context_results_path: Path | None = None,
) -> dict[str, object]:
    history_cases, history_model = _load_cases(history_results_path)
    recent_cases, recent_model = _load_cases(recent_results_path)
    modes = [
        {
            "id": "history",
            "label": "Across history",
            "description": "Five time-stratified cases per conversation, spanning the full archive.",
            "cases": history_cases,
            "sourceOne": "luna",
            "sourceTwo": "human",
            "sourceLabels": {"luna": "Luna", "human": "Real Roland"},
        },
        {
            "id": "recent",
            "label": "Recent holdout",
            "description": "The latest 15% of sessions, tested only against earlier examples.",
            "cases": recent_cases,
            "sourceOne": "luna",
            "sourceTwo": "human",
            "sourceLabels": {"luna": "Luna", "human": "Real Roland"},
        },
    ]
    if checkpoint_results_path is not None:
        checkpoint_mode = _checkpoint_mode(checkpoint_results_path)
        if checkpoint_mode is not None:
            modes.insert(0, checkpoint_mode)
    if finetuned_results_path is not None:
        finetuned_mode = _finetuned_mode(finetuned_results_path)
        if finetuned_mode is not None:
            modes.insert(0, finetuned_mode)
    if gemma_results_path is not None:
        gemma_mode = _gemma_mode(gemma_results_path)
        if gemma_mode is not None:
            modes.insert(0, gemma_mode)
    luna_fixed_modes = _luna_fixed_modes(luna_fixed_results_path, luna_context_results_path)
    modes[0:0] = luna_fixed_modes
    identity = "|".join(
        f"{mode['id']}:{case['id']}"
        for mode in modes
        for case in mode["cases"]
    )
    payload: dict[str, object] = {
        "title": "Roland or Robot?",
        "model": history_model or recent_model,
        "datasetId": hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16],
        "defaultMode": (
            "gemma"
            if any(mode["id"] == "gemma" for mode in modes)
            else str(luna_fixed_modes[0]["id"])
            if luna_fixed_modes
            else "finetuned"
            if any(mode["id"] == "finetuned" for mode in modes)
            else "checkpoints"
            if any(mode["id"] == "checkpoints" for mode in modes)
            else "history"
        ),
        "modes": modes,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "window.REVIEW_DATA = " + json.dumps(payload, ensure_ascii=False) + ";\n",
        encoding="utf-8",
    )
    return payload

