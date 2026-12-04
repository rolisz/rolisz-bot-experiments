from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .review_app import generated_option


def clean_generated_reply(text: str) -> str:
    cleaned = text
    # Qwen's chat template opens a hidden thinking block in the generation
    # prompt.  Non-thinking replies often begin by closing that block, so the
    # opening tag is not part of the generated text but the closing tag is.
    # If a full thought is generated, expose only the answer after it.
    if "</think>" in cleaned:
        cleaned = cleaned.rsplit("</think>", 1)[1]
    for token in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
        cleaned = cleaned.split(token, 1)[0]
    return cleaned.strip()


def replies_are_identical(first: str, second: str) -> bool:
    """Treat whitespace/casing-only differences as the same blind option."""
    normalize = lambda value: " ".join(value.split()).casefold()
    return normalize(first) == normalize(second)


def generate_checkpoint_review(
    cases_path: Path,
    output_path: Path,
    model_path: str,
    candidates: list[tuple[str, str]],
    max_tokens: int = 96,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> list[dict[str, object]]:
    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    with cases_path.open("r", encoding="utf-8") as handle:
        cases = [json.loads(line) for line in handle if line.strip()]
    generated_by_candidate: dict[str, dict[str, str]] = {}

    for label, adapter_path in candidates:
        model, tokenizer = load(model_path, adapter_path=adapter_path)
        outputs: dict[str, str] = {}
        for index, case in enumerate(cases, start=1):
            identifier = str(case["id"])
            seed = int(hashlib.sha256(identifier.encode("utf-8")).hexdigest()[:8], 16)
            mx.random.seed(seed)
            prompt = tokenizer.apply_chat_template(
                case["context"], add_generation_prompt=True, tokenize=False
            )
            sampler = make_sampler(temp=temperature, top_p=top_p)
            reply = generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=max_tokens,
                sampler=sampler,
                verbose=False,
            )
            outputs[identifier] = clean_generated_reply(reply)
            print(f"{label}: generated {index}/{len(cases)}", flush=True)
        generated_by_candidate[label] = outputs
        del model, tokenizer
        mx.clear_cache()

    first_label, _ = candidates[0]
    second_label, _ = candidates[1]
    results: list[dict[str, object]] = []
    for case in cases:
        identifier = str(case["id"])
        first_reply = generated_by_candidate[first_label][identifier]
        second_reply = generated_by_candidate[second_label][identifier]
        if replies_are_identical(first_reply, second_reply):
            print(f"Skipped identical replies for {identifier}", flush=True)
            continue
        first_is_a = generated_option(f"checkpoint:{identifier}") == "A"
        results.append(
            {
                "id": identifier,
                "conversation": case["conversation"],
                "target_at": case["target_at"],
                "context": case["context"],
                "optionA": first_reply if first_is_a else second_reply,
                "optionB": second_reply if first_is_a else first_reply,
                "sourceA": first_label if first_is_a else second_label,
                "sourceB": second_label if first_is_a else first_label,
                "candidateOne": first_label,
                "candidateTwo": second_label,
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
    return results
