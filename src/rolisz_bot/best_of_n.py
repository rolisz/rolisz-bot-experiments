from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from .checkpoint_review import clean_generated_reply
from .dataset import SYSTEM_PROMPT

# Half the samples at the setting used in the rating review, half at the old
# default, so one review also shows whether lower temperature alone helps.
DEFAULT_SETTINGS = ((1.0, 1.0),) * 4 + ((0.7, 0.9),) * 4


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _seed(*parts: object) -> int:
    return int(hashlib.sha256(":".join(map(str, parts)).encode("utf-8")).hexdigest()[:8], 16)


def generate_samples(
    cases_path: Path,
    output_path: Path,
    model_path: str,
    adapter_path: str,
    settings: tuple[tuple[float, float], ...] = DEFAULT_SETTINGS,
    max_tokens: int = 96,
) -> list[dict[str, Any]]:
    """Sample several replies per case, keeping each one's log-probability for rerankers."""
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    cases = _load_jsonl(cases_path)
    model, tokenizer = load(model_path, adapter_path=adapter_path)
    results: list[dict[str, Any]] = []
    for index, case in enumerate(cases, start=1):
        identifier = str(case["id"])
        messages = [{"role": "system", "content": case.get("system", SYSTEM_PROMPT)}, *case["context"]]
        prompt = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
        )
        samples = []
        for sample_index, (temperature, top_p) in enumerate(settings):
            mx.random.seed(_seed(identifier, sample_index))
            text, logprob, tokens = "", 0.0, 0
            for response in stream_generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=max_tokens,
                sampler=make_sampler(temp=temperature, top_p=top_p),
            ):
                text += response.text
                # The logprobs vector is the model's own distribution, before sampling.
                logprob += response.logprobs[response.token].item()
                tokens += 1
            samples.append(
                {
                    "text": clean_generated_reply(text),
                    "temperature": temperature,
                    "top_p": top_p,
                    "logprob": logprob,
                    "tokens": tokens,
                }
            )
        results.append({"id": identifier, "samples": samples})
        print(f"sampled {index}/{len(cases)}", flush=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
    return results


def _normalize(text: str) -> str:
    return " ".join(text.split()).casefold()


def build_tick_set(
    cases_path: Path, samples_path: Path, output_path: Path, set_id: str
) -> dict[str, Any]:
    """One screen per case listing each distinct sampled reply once, in a shuffled order.

    Duplicates are merged so a repeated "Yup" is judged once; `samples` keeps the
    indices it stands for, so best-of-n and reranker scores can be recomputed per sample.
    """
    cases = _load_jsonl(cases_path)
    sampled = {str(row["id"]): row["samples"] for row in _load_jsonl(samples_path)}
    items: list[dict[str, Any]] = []
    for case in cases:
        identifier = str(case["id"])
        if identifier not in sampled:
            raise ValueError(f"No samples for case {identifier}.")
        distinct: dict[str, dict[str, Any]] = {}
        for sample_index, sample in enumerate(sampled[identifier]):
            key = _normalize(sample["text"])
            if key not in distinct:
                distinct[key] = {"key": f"r{len(distinct)}", "text": sample["text"], "samples": []}
            distinct[key]["samples"].append(sample_index)
        replies = list(distinct.values())
        random.Random(_seed(set_id, identifier)).shuffle(replies)
        items.append(
            {
                "id": identifier,
                "conversation": case["conversation"],
                "targetAt": case["target_at"],
                "header": case.get("system", ""),
                "context": case["context"],
                "replies": replies,
            }
        )
    payload = {"setId": set_id, "cases": items}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "window.TICK_DATA = " + json.dumps(payload, ensure_ascii=False) + ";\n", encoding="utf-8"
    )
    return payload
