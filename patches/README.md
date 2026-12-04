# Chat template alignment

In mlx-lm 0.32.2, `ChatDataset` renders a complete training exchange and masks a prefix measured by separately rendering the conversation with a generation prompt. The tokenizer wrapper can enable thinking by default. The experiments generated replies with thinking disabled, creating a format mismatch.

Gemma's non-thinking generation prefix also contains an empty thought block. The patched final assistant target must contain the same block before the reply, so the prefix and loss boundary agree.

`scripts/patch_chat_template.py` applies small transformations to a locally downloaded template and retains a backup. It fails on unrecognized structures instead of silently assuming the template is compatible. `--verify` uses the real MLX `ChatDataset`, checking exact token-prefix alignment and that the supervised suffix starts with the expected reply.

```bash
uv run python scripts/patch_chat_template.py models/gemma-4-12B-it-4bit --family gemma --verify
```

The 31B experiment reused the compatible patched 12B canonical template, rather than the older 31B template's tool-rendering implementation. To reproduce that choice, supply the already downloaded/patched 12B file through `--reference-template`. Vendor templates are not bundled in this repository.

For the Qwen3.8 training smoke run, `--family qwen` changes the undefined-thinking defaults while preserving explicit thinking requests. This reproduces the default-mode patch used for that attempt. It does not resolve the DeltaNet backpropagation/memory limitation.

The companion verification also exposed a remaining limitation of that historical Qwen patch: MLX's wrapper explicitly supplies thinking mode, so changing only undefined defaults does not align its training prefix with non-thinking generation. `--verify` detects this mismatch. The Gemma patch passes the actual MLX check; Qwen's incomplete training attempt should not be treated as a verified training recipe.
