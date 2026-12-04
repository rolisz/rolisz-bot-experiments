from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .checkpoint_review import clean_generated_reply
from .context_eval import build_fixed_cases
from .dataset import SYSTEM_PROMPT
from .evaluation import load_records


def run_local_fewshot(
    cases_path: Path,
    examples_path: Path,
    output_path: Path,
    model_path: str,
    model_label: str,
    retrieval_examples: int = 5,
    max_tokens: int = 160,
    temperature: float = 0.7,
    top_p: float = 0.8,
    top_k: int = 20,
) -> int:
    """Luna's exact prompt (same-chat few-shots, no life context), answered by a local base model.

    The defaults are Qwen's recommended non-thinking sampling settings.
    """
    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    eval_cases = build_fixed_cases(
        load_records(cases_path), load_records(examples_path), retrieval_examples, timeline=None
    )
    model, tokenizer = load(model_path)
    sampler = make_sampler(temp=temperature, top_p=top_p, top_k=top_k)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for index, case in enumerate(eval_cases, start=1):
            identifier = str(case.record["id"])
            mx.random.seed(int(hashlib.sha256(identifier.encode("utf-8")).hexdigest()[:8], 16))
            messages = [{"role": "system", "content": SYSTEM_PROMPT}, *case.model_input]
            prompt = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
            )
            reply = clean_generated_reply(
                generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=sampler)
            )
            result = {
                "id": identifier,
                "conversation": case.record["conversation"],
                "target_at": case.record["target_at"],
                "expected": case.record["expected"],
                "generated": reply,
                "model": model_label,
                "retrieved_ids": case.retrieved_ids,
            }
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"{model_label}: {index}/{len(eval_cases)}", flush=True)
    return len(eval_cases)
