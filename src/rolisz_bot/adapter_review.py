from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .checkpoint_review import clean_generated_reply, replies_are_identical
from .dataset import SYSTEM_PROMPT


def generate_adapter_review(
    cases_path: Path,
    output_path: Path,
    model_path: str,
    adapter_path: str,
    model_label: str,
    max_tokens: int = 96,
    temperature: float = 0.7,
    top_p: float = 0.9,
    keep_exact_matches: bool = False,
) -> tuple[list[dict[str, object]], int]:
    """Generate one model reply per fixed case for blind human comparison."""
    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    with cases_path.open("r", encoding="utf-8") as handle:
        cases = [json.loads(line) for line in handle if line.strip()]

    model, tokenizer = load(model_path, adapter_path=adapter_path)
    results: list[dict[str, object]] = []
    exact_matches = 0
    for index, case in enumerate(cases, start=1):
        identifier = str(case["id"])
        seed = int(hashlib.sha256(identifier.encode("utf-8")).hexdigest()[:8], 16)
        mx.random.seed(seed)
        messages = [
            # v2 cases carry their own chat header instead of the style instruction.
            {"role": "system", "content": case.get("system", SYSTEM_PROMPT)},
            *case["context"],
        ]
        prompt = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )
        reply = clean_generated_reply(
            generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=max_tokens,
                sampler=make_sampler(temp=temperature, top_p=top_p),
                verbose=False,
            )
        )
        expected = str(case["expected"]).strip()
        is_exact = replies_are_identical(reply, expected)
        exact_matches += int(is_exact)
        # A blind review can't show two identical options, but length and
        # distribution analyses need every reply.
        if is_exact and not keep_exact_matches:
            print(f"Exact match omitted: {identifier}", flush=True)
            continue
        results.append(
            {
                "id": identifier,
                "conversation": case["conversation"],
                "target_at": case["target_at"],
                "context": case["context"],
                "expected": expected,
                "generated": reply,
                "model": model_label,
                "exact_match": is_exact,
            }
        )
        print(f"{model_label}: generated {index}/{len(cases)}", flush=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
    return results, exact_matches
