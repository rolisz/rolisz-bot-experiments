from __future__ import annotations

import hashlib
import json
import os
import random
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from .checkpoint_review import clean_generated_reply
from .dataset import (
    PLACEHOLDER_TEXTS,
    _with_media_placeholders,
    conversation_name,
)
from .live_engine import build_live_prompt
from .mlx_data import _token_count, fit_chat_messages
from .mlx_v2 import _evenly_spaced, chat_header, prompt_mask_aligned, reply_key
from .retrieval import conversation_label, retrieve
from .whatsapp import build_sessions, messages_to_turns, parse_whatsapp_file


EXCLUDED_CONVERSATIONS: frozenset[str] = frozenset()


def _make_dated_examples_for_file(
    path: Path,
    *,
    self_name: str = "Roland Szabo",
    context_turns: int = 12,
    session_hours: float = 6.0,
    validation_fraction: float = 0.10,
    test_fraction: float = 0.05,
) -> list[dict[str, Any]]:
    """Build cross-session dated examples while preserving session-level chronological splits."""
    parsed = parse_whatsapp_file(path)
    conv = conversation_name(path)
    messages = _with_media_placeholders(parsed)
    sessions = build_sessions(messages, session_gap=timedelta(hours=session_hours))

    # Flatten all turns across the whole chat so context carries across session boundaries,
    # while recording each turn's session_id for clean chronological train/val/test splitting.
    flat_turns: list[tuple[int, str, Any]] = []
    for session_idx, session in enumerate(sessions):
        session_started_at = session[0].timestamp.isoformat()
        for turn in messages_to_turns(session):
            flat_turns.append((session_idx, session_started_at, turn))

    num_sessions = len(sessions)
    if num_sessions >= 3:
        test_sessions = max(1, int(round(num_sessions * test_fraction)))
        val_sessions = max(1, int(round(num_sessions * validation_fraction)))
        while val_sessions + test_sessions >= num_sessions:
            if val_sessions > 1:
                val_sessions -= 1
            elif test_sessions > 1:
                test_sessions -= 1
            else:
                break
        test_start = num_sessions - test_sessions
        val_start = test_start - val_sessions
    else:
        val_start = num_sessions
        test_start = num_sessions

    examples: list[dict[str, Any]] = []
    for idx, (session_idx, session_started_at, turn) in enumerate(flat_turns):
        if turn.sender != self_name or idx == 0:
            continue
        response = "\n".join(
            line for line in turn.text.splitlines() if line not in PLACEHOLDER_TEXTS
        ).strip()
        if not response:
            continue

        preceding_slice = flat_turns[max(0, idx - context_turns) : idx]
        if not any(item[2].sender != self_name for item in preceding_slice):
            continue
        first_external = next(
            i for i, item in enumerate(preceding_slice) if item[2].sender != self_name
        )
        preceding = preceding_slice[first_external:]

        context = [
            {
                "role": "assistant" if item[2].sender == self_name else "user",
                "content": item[2].text,
                "timestamp": item[2].started_at.isoformat(timespec="seconds"),
            }
            for item in preceding
        ]
        delay = (turn.started_at - preceding[-1][2].ended_at).total_seconds()
        split = (
            "test"
            if session_idx >= test_start
            else "validation"
            if session_idx >= val_start
            else "train"
        )
        raw_id = f"{conv}:{turn.started_at.isoformat()}:{response}".encode("utf-8")
        ex_id = hashlib.sha256(raw_id).hexdigest()[:16]
        examples.append(
            {
                "id": ex_id,
                "conversation": conv,
                "session_started_at": session_started_at,
                "target_at": turn.started_at.isoformat(timespec="seconds"),
                "context": context,
                "full_context": context,
                "response": response,
                "response_delay_seconds": delay,
                "split": split,
            }
        )
    return examples


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _select_high_signal_subset(
    records: list[dict[str, Any]],
    *,
    target_count: int,
    max_short_fraction: float = 0.10,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Filter for high-signal, answerable RO/EN turns and sample evenly across chats & time."""
    eligible: list[dict[str, Any]] = []
    for rec in records:
        ctx = rec.get("context") or []
        if len(ctx) < 3:
            continue
        last_msg = str(ctx[-1].get("content", "")).strip()
        if last_msg in PLACEHOLDER_TEXTS:
            continue
        delay = float(rec.get("response_delay_seconds", 0))
        resp = str(rec.get("response", "")).strip()
        if delay > 3600 or not resp or len(resp) > 500:
            continue
        eligible.append(rec)

    if not eligible:
        return []

    # Cap dominant chat at 2x second largest.
    by_conv: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in eligible:
        by_conv[str(rec["conversation"])].append(rec)
    sizes = sorted((len(v) for v in by_conv.values()), reverse=True)
    cap = int(sizes[1] * 2.0) if len(sizes) > 1 else sizes[0]
    balanced = [
        rec for items in by_conv.values() for rec in _evenly_spaced(items, cap)
    ]

    # Deduplicate over-represented exact replies.
    by_reply: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in balanced:
        by_reply[reply_key(str(rec["response"]))].append(rec)
    deduped = [
        rec for items in by_reply.values() for rec in _evenly_spaced(items, 25)
    ]

    short = [r for r in deduped if len(str(r["response"]).strip()) <= 6]
    substantive = [r for r in deduped if len(str(r["response"]).strip()) > 6]

    max_short = int(target_count * max_short_fraction)
    chosen_short = _evenly_spaced(short, min(max_short, len(short)))
    remaining = max(0, target_count - len(chosen_short))

    # Proportional per-conversation sampling for substantive replies, evenly spaced in time.
    sub_by_conv: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in substantive:
        sub_by_conv[str(rec["conversation"])].append(rec)
    total_sub = sum(len(v) for v in sub_by_conv.values())
    chosen_sub: list[dict[str, Any]] = []
    if total_sub <= remaining:
        chosen_sub = substantive
    else:
        for conv, items in sorted(sub_by_conv.items()):
            quota = max(1, round(remaining * len(items) / total_sub))
            chosen_sub.extend(_evenly_spaced(items, min(quota, len(items))))
        rng = random.Random(seed)
        if len(chosen_sub) > remaining:
            rng.shuffle(chosen_sub)
            chosen_sub = chosen_sub[:remaining]

    combined = chosen_short + chosen_sub
    combined.sort(key=lambda r: (str(r["conversation"]), str(r["target_at"]), str(r["id"])))
    return combined


def prepare_v3_corpus(
    *,
    input_dir: Path = Path("chats"),
    output_dir: Path = Path("artifacts/v3"),
    rating_cases_path: Path = Path("artifacts/rating_v1/cases.jsonl"),
    train_target_count: int = 3200,
    valid_target_count: int = 240,
    excluded_conversations: tuple[str, ...] = (),
) -> dict[str, Any]:
    excluded = set(excluded_conversations)
    input_paths = sorted(p for p in input_dir.rglob("*.txt") if p.is_file())
    all_examples: list[dict[str, Any]] = []
    for path in input_paths:
        conv = conversation_name(path)
        if conv in excluded:
            continue
        all_examples.extend(_make_dated_examples_for_file(path))

    train_all = [r for r in all_examples if r["split"] == "train"]
    valid_all = [r for r in all_examples if r["split"] == "validation"]

    distill_train = _select_high_signal_subset(train_all, target_count=train_target_count)
    distill_valid = _select_high_signal_subset(valid_all, target_count=valid_target_count)

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_dir / "all_examples.jsonl", all_examples)
    _write_jsonl(output_dir / "distill_source_train.jsonl", distill_train)
    _write_jsonl(output_dir / "distill_source_valid.jsonl", distill_valid)

    # Enrich the 47 non-Hungarian rating_v1 cases with full cross-session dated context!
    eval47: list[dict[str, Any]] = []
    if rating_cases_path.exists():
        by_moment: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for rec in all_examples:
            if rec["split"] != "train":
                by_moment[(str(rec["conversation"]), str(rec["target_at"])[:16])].append(rec)
        for case in _load_jsonl(rating_cases_path):
            conv = str(case["conversation"])
            if conv in excluded:
                continue
            candidates = by_moment.get((conv, str(case["target_at"])[:16]), [])
            matched = None
            expected = str(case["expected"]).strip()
            for cand in candidates:
                if str(cand["response"]).strip() == expected:
                    matched = cand
                    break
            if matched is None and candidates:
                matched = candidates[0]
            eval47.append(
                {
                    "id": case["id"],
                    "conversation": conv,
                    "target_at": case["target_at"],
                    "expected": expected,
                    "context": matched["context"] if matched is not None else case["context"],
                }
            )
        _write_jsonl(output_dir / "eval47_dated.jsonl", eval47)

    report = {
        "excluded_conversations": sorted(excluded),
        "total_examples": len(all_examples),
        "train_pool": len(train_all),
        "valid_pool": len(valid_all),
        "distill_train": len(distill_train),
        "distill_valid": len(distill_valid),
        "eval47_dated": len(eval47),
        "distill_train_by_conversation": dict(
            Counter(str(r["conversation"]) for r in distill_train).most_common()
        ),
    }
    (output_dir / "v3_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def distill_split_with_luna(
    *,
    source_path: Path,
    all_examples_path: Path,
    output_path: Path,
    env_file: Path = Path(".env"),
    model: str = "gpt-6-luna",
    reasoning_effort: str = "low",
    retrieval_examples: int = 5,
    workers: int = 12,
) -> dict[str, int]:
    """Generate clean Luna + 5-shot replies for each turn in source_path (resumable)."""
    load_dotenv(env_file)
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is missing from .env")

    source_records = _load_jsonl(source_path)
    all_examples = _load_jsonl(all_examples_path)
    train_by_conv: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in all_examples:
        if rec.get("split") == "train":
            train_by_conv[str(rec["conversation"])].append(rec)

    done_ids: set[str] = set()
    if output_path.exists():
        for rec in _load_jsonl(output_path):
            done_ids.add(str(rec["id"]))

    todo = [r for r in source_records if str(r["id"]) not in done_ids]
    print(
        f"Distilling {source_path.name}: {len(done_ids)} already done, {len(todo)} remaining",
        flush=True,
    )
    if not todo:
        return {"done": len(done_ids), "generated": 0, "errors": 0}

    client = OpenAI(timeout=90.0, max_retries=3)

    def _run_one(rec: dict[str, Any]) -> dict[str, Any]:
        conv = str(rec["conversation"])
        chat_name = conversation_label(conv)
        target_at = str(rec["target_at"])
        # Only retrieve strictly earlier sessions from the same conversation.
        session_start = str(rec.get("session_started_at", target_at))
        pool = [
            cand
            for cand in train_by_conv.get(conv, [])
            if str(cand.get("target_at", "")) < session_start
        ]
        if not pool:
            pool = [cand for cand in train_by_conv.get(conv, []) if cand["id"] != rec["id"]]
        query = "\n".join(str(item.get("content", "")) for item in rec["context"][-6:])
        matches = retrieve(pool, query, retrieval_examples)
        instructions, messages = build_live_prompt(
            chat_name=chat_name,
            context=rec["context"],
            matches=matches,
        )
        response = client.responses.create(
            model=model,
            instructions=instructions,
            input=messages,  # type: ignore[arg-type]
            reasoning={"effort": reasoning_effort},  # type: ignore[arg-type]
            max_output_tokens=200,
            store=False,
        )
        luna_reply = response.output_text.strip()
        return {
            **rec,
            "luna_reply": luna_reply,
            "luna_model": model,
            "retrieved_ids": [str(m.record.get("id", "")) for m in matches],
        }

    generated = 0
    errors = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as handle:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_run_one, rec): rec for rec in todo}
            for completed, future in enumerate(as_completed(futures), start=1):
                try:
                    result = future.result()
                except Exception as exc:
                    errors += 1
                    rec = futures[future]
                    print(f"  error on {rec['id']}: {exc}", flush=True)
                else:
                    if result["luna_reply"]:
                        handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                        handle.flush()
                        generated += 1
                if completed % 100 == 0 or completed == len(todo):
                    print(
                        f"  {source_path.name}: {completed}/{len(todo)} "
                        f"(ok={generated}, err={errors})",
                        flush=True,
                    )
    return {"done": len(done_ids) + generated, "generated": generated, "errors": errors}


def _has_stray_non_latin(text: str) -> bool:
    """Detect stray CJK/Indic/Cyrillic/Thai glitch tokens while allowing Latin, diacritics, and emoji."""
    for ch in text:
        if ord(ch) < 0x0250 or ch in "ăâîșțĂÂÎȘȚşţŞŢ—–…„”«»€£°•":
            continue
        cat = unicodedata.category(ch)
        if cat.startswith(("S", "P", "C", "Z", "M")):
            continue
        if "LATIN" in unicodedata.name(ch, ""):
            continue
        return True
    return False


def _v3_mlx_messages(record: dict[str, Any], reply_text: str) -> list[dict[str, str]]:
    """Context-distilled chat format: compact header + cross-session turns (no 5-shot dump)."""
    context_clean = [
        {"role": str(m["role"]), "content": str(m["content"])}
        for m in record["context"]
    ]
    return [
        {"role": "system", "content": chat_header(str(record["conversation"]), str(record["target_at"]))},
        *context_clean,
        {"role": "assistant", "content": reply_text},
    ]


def export_mlx_v3(
    *,
    distilled_train_path: Path = Path("artifacts/v3/luna_distilled_train.jsonl"),
    distilled_valid_path: Path = Path("artifacts/v3/luna_distilled_valid.jsonl"),
    eval47_path: Path = Path("artifacts/v3/eval47_dated.jsonl"),
    output_dir: Path = Path("artifacts/mlx_data_v3"),
    tokenizer_path: str = "models/Qwen3.8-27B-4bit",
    max_seq_length: int = 1024,
    real_mix_fraction: float = 0.25,
    seed: int = 42,
) -> dict[str, Any]:
    """Export context-distilled v3 training/val/test JSONL for mlx-lm LoRA."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    rng = random.Random(seed)

    def _build_split(records: list[dict[str, Any]], *, allow_real_mix: bool) -> tuple[list[dict[str, Any]], dict[str, int]]:
        rows: list[dict[str, Any]] = []
        trimmed = skipped = real_used = luna_used = 0
        for rec in records:
            luna_reply = str(rec.get("luna_reply", "")).strip()
            real_reply = str(rec.get("response", "")).strip()
            if not luna_reply or _has_stray_non_latin(luna_reply):
                skipped += 1
                continue
            use_real = (
                allow_real_mix
                and len(real_reply) >= 15
                and len(real_reply) <= 240
                and rng.random() < real_mix_fraction
            )
            target = real_reply if use_real else luna_reply
            messages = _v3_mlx_messages(rec, target)
            fitted = fit_chat_messages(messages, tokenizer, max_seq_length)
            if fitted is None:
                skipped += 1
                continue
            if not prompt_mask_aligned(fitted, tokenizer):
                raise ValueError(
                    f"Prompt mask not aligned for {tokenizer_path}! Patch chat_template.jinja first."
                )
            trimmed += int(len(fitted) < len(messages))
            if use_real:
                real_used += 1
            else:
                luna_used += 1
            rows.append({"messages": fitted})
        rng.shuffle(rows)
        return rows, {
            "kept": len(rows),
            "luna_targets": luna_used,
            "real_targets": real_used,
            "trimmed": trimmed,
            "skipped": skipped,
        }

    train_rows, train_stats = _build_split(_load_jsonl(distilled_train_path), allow_real_mix=True)
    valid_rows, valid_stats = _build_split(_load_jsonl(distilled_valid_path), allow_real_mix=False)

    test_rows: list[dict[str, Any]] = []
    if eval47_path.exists():
        for case in _load_jsonl(eval47_path):
            messages = _v3_mlx_messages(case, str(case["expected"]))
            fitted = fit_chat_messages(messages, tokenizer, max_seq_length)
            if fitted is not None and prompt_mask_aligned(fitted, tokenizer):
                test_rows.append({"messages": fitted})

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_dir / "train.jsonl", train_rows)
    _write_jsonl(output_dir / "valid.jsonl", valid_rows)
    _write_jsonl(output_dir / "test.jsonl", test_rows or valid_rows[:40])

    report = {
        "tokenizer": tokenizer_path,
        "max_seq_length": max_seq_length,
        "train": train_stats,
        "valid": valid_stats,
        "test": {"kept": len(test_rows)},
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def run_qwen_thinking_baseline(
    *,
    cases_path: Path = Path("artifacts/v3/eval47_dated.jsonl"),
    all_examples_path: Path = Path("artifacts/v3/all_examples.jsonl"),
    output_path: Path = Path("artifacts/v3/qwen38_27b_dated_lowthink_eval47.jsonl"),
    model_path: str = "models/Qwen3.8-27B-4bit",
    retrieval_examples: int = 5,
    max_tokens: int = 384,
    temperature: float = 0.7,
) -> int:
    """Run Qwen3.8-27B-4bit few-shot with dated cross-session context and low thinking."""
    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    cases = _load_jsonl(cases_path)
    all_examples = _load_jsonl(all_examples_path)
    train_by_conv: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in all_examples:
        if rec.get("split") == "train":
            train_by_conv[str(rec["conversation"])].append(rec)

    model, tokenizer = load(model_path)
    sampler = make_sampler(temp=temperature, top_p=0.9, min_p=0.05)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for idx, case in enumerate(cases, start=1):
            conv = str(case["conversation"])
            chat_name = conversation_label(conv)
            query = "\n".join(str(m.get("content", "")) for m in case["context"][-6:])
            matches = retrieve(train_by_conv.get(conv, []), query, retrieval_examples)
            instructions, user_messages = build_live_prompt(
                chat_name=chat_name,
                context=case["context"],
                matches=matches,
            )
            messages = [{"role": "system", "content": instructions}, *user_messages]
            prompt = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=True,
                reasoning_effort="low",
            )
            mx.random.seed(int(hashlib.sha256(str(case["id"]).encode("utf-8")).hexdigest()[:8], 16))
            raw = generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=sampler)
            reply = clean_generated_reply(raw)
            row = {
                "id": case["id"],
                "conversation": conv,
                "target_at": case["target_at"],
                "expected": case["expected"],
                "generated": reply,
                "raw": raw,
                "model": "Qwen3.8-27B (dated + low-think)",
                "retrieved_ids": [str(m.record.get("id", "")) for m in matches],
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"qwen38-lowthink: {idx}/{len(cases)} ({conv})", flush=True)
    return len(cases)
