"""Small transformations for downloaded templates; vendor templates are not bundled."""
from __future__ import annotations

import json
import re
from pathlib import Path


def patch_template(text: str, family: str) -> str:
    if family == "gemma":
        if "<|turn>" not in text or "thinking_text" not in text:
            raise ValueError("Unrecognized Gemma template; inspect it before patching.")
        assignment = r"\{%- set enable_thinking = [^\n]*? -%\}"
        if re.search(assignment, text):
            text = re.sub(assignment, "{%- set enable_thinking = false -%}", text, count=1)
        elif "{{- bos_token -}}" in text:
            text = text.replace("{{- bos_token -}}", "{%- set enable_thinking = false -%}\n{{- bos_token -}}", 1)
        else:
            raise ValueError("Cannot locate the Gemma thinking-mode setup.")
        marker = "elif role == 'model' and loop.index0 > ns_turn.last_user_idx"
        if marker not in text:
            pattern = r"(\{%- if thinking_text[^\n]*?-%\}.*?)(\{%- endif -%\})"
            branch = "{%- elif role == 'model' and loop.index0 > ns_turn.last_user_idx -%}\n        {{- '<|channel>thought\\n<channel|>' -}}\n    "
            text, count = re.subn(pattern, lambda m: m[1] + branch + m[2], text, count=1, flags=re.S)
            if count != 1:
                raise ValueError("Cannot locate the Gemma assistant thinking block.")
        return text
    if family == "qwen":
        replacements = {
            "if enable_thinking is undefined or enable_thinking is true": "if enable_thinking is defined and enable_thinking is true",
            "if enable_thinking is defined and enable_thinking is false": "if enable_thinking is undefined or enable_thinking is false",
        }
        for old, new in replacements.items():
            if old in text:
                text = text.replace(old, new, 1)
            elif new not in text:
                raise ValueError("Unrecognized Qwen thinking-mode condition.")
        return text
    raise ValueError(f"Unknown template family: {family}")


def patch_model(model_dir: Path, family: str, reference_template: Path | None = None) -> bool:
    path = model_dir / "chat_template.jinja"
    original = path.read_text(encoding="utf-8")
    source = reference_template.read_text(encoding="utf-8") if reference_template else original
    patched = patch_template(source, family)
    if patched == original:
        return False
    backup = path.with_suffix(".original.jinja")
    if not backup.exists():
        backup.write_text(original, encoding="utf-8")
    path.write_text(patched, encoding="utf-8")
    config_path = model_dir / "tokenizer_config.json"
    if config_path.exists():
        config = json.loads(config_path.read_text())
        if isinstance(config.get("chat_template"), str):
            backup_config = model_dir / "tokenizer_config.original.json"
            if not backup_config.exists():
                backup_config.write_text(config_path.read_text())
            config["chat_template"] = patched
            config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    return True


def verify_alignment(model_dir: Path, messages: list[dict[str, str]]) -> None:
    from mlx_lm.tuner.datasets import ChatDataset
    from mlx_lm.utils import load_tokenizer

    tokenizer = load_tokenizer(model_dir)
    tokens, offset = ChatDataset([], tokenizer, mask_prompt=True).process({"messages": messages})
    generation = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True, enable_thinking=False)
    if tokens[:offset] != generation:
        raise ValueError("MLX training prefix differs from the non-thinking generation prefix.")
    suffix = tokenizer.decode(tokens[offset:])
    if not suffix.startswith(messages[-1]["content"]):
        raise ValueError("Masked reply starts before or after the expected target.")
