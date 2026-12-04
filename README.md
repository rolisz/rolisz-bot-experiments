# rolisz_bot experiments

Code, training configurations, and anonymous evaluation records for an experiment in predicting Roland's next WhatsApp reply. The best local recipe produced sendable replies in **35/47 reviewed cases**, compared with **16/47** for the earlier raw-history recipe at those historical moments.

The private conversations, generated chat replies, model weights, and adapters are not included. The published votes let readers recompute the reported scores; reproducing model quality requires new conversation data and human ratings.

## Start here

- [Experiment cards](EXPERIMENT_CARDS.md) describe the setups, results, and comparison limits.
- [Experiment map](docs/EXPERIMENTS.md) links the cards to configurations and commands.
- [Results and methodology](results/README.md) explains the anonymous records and evaluation populations.
- [Template fixes](patches/README.md) explains the training/generation mismatch.
- [Changes in this companion copy](docs/COMPANION_COPY.md) records small packaging and anonymization changes.

## Install

Use Python 3.11 or newer and `uv`:

```bash
uv sync --locked
uv run rolisz-bot --help
```

Parsing, review-data creation, and the public results calculations do not require a GPU. Local model training and generation use MLX on Apple Silicon. The recorded experiments ran on an M4 Max; the lockfile resolves mlx-lm 0.32.2.

```bash
uv sync --locked --extra training
```

## Try the fictional example

All messages in `examples/` are fictional. These preparation commands make no model or API calls:

```bash
uv run rolisz-bot prepare --input-dir examples/chats --output-dir artifacts/demo \
  --validation-fraction 0.10 --test-fraction 0.20 --media-placeholders
uv run rolisz-bot retrieve --data artifacts/demo/examples.jsonl \
  --query "meet at the park" --limit 3
uv run rolisz-bot build-rating-review --cases examples/review_cases.jsonl \
  --set-dir artifacts/demo_review --count 1 --reply demo=examples/review_replies.jsonl
uv run rolisz-bot serve-review --data artifacts/demo/examples.jsonl
```

Open `http://127.0.0.1:8765/rate.html` to rate the fictional real/demo replies. The demo reply is handwritten, not a model result. Generated review data and votes go to ignored local files.

## Recompute the published numbers

This command uses only the anonymous records in `results/`, requires no third-party packages, and makes no network requests:

```bash
python3 scripts/summarize_results.py --check
```

Without `--check`, it rewrites `results/summary.json`. The calculations cover send/edit/no counts, paired comparisons, repeat-rating agreement, sampling results, and best-of-eight selection.

## Use your own exports

Put WhatsApp text exports under `chats/`, which is ignored by Git. The original experiment defaults to the target sender `Roland Szabo`. `prepare --self-name` changes the parsed sender; adapting the application to a different persona also requires updating `SYSTEM_PROMPT` in `dataset.py` and `SELF_NAME` in `mlx_v2.py`.

```bash
uv run rolisz-bot prepare --input-dir chats --output-dir artifacts \
  --validation-fraction 0.10 --test-fraction 0.05
uv run rolisz-bot prepare --input-dir chats --output-dir artifacts/v2 \
  --validation-fraction 0.10 --test-fraction 0.05 --media-placeholders
```

The first command recreates the original representation; the second retains media/call placeholders for the v2 recipe. Splits are chronological by whole session within each conversation.

## Download and patch a local model

For the Gemma 12B experiment:

```bash
uv run mlx_lm.convert --hf-path google/gemma-4-12B-it \
  --mlx-path models/gemma-4-12B-it-4bit --quantize --q-bits 4
uv run python scripts/patch_chat_template.py models/gemma-4-12B-it-4bit \
  --family gemma --verify
uv run rolisz-bot prepare-mlx-v2
```

Model access and licenses are controlled by their publishers. Downloaded weights stay under ignored `models/`. The patch script modifies local tokenizer templates and retains backups; it does not redistribute a vendor template.

## Train the raw-history recipes

```bash
uv run rolisz-bot train --config training/gemma4_12b_v2_epoch.yaml
uv run rolisz-bot train --config training/gemma4_12b_v2_b8_epoch.yaml
```

These are separate runs with distinct adapter folders. Configs retain W&B tracking settings. Copy `.env.example` to `.env` and supply your own keys if tracking is desired, or remove `report_to: wandb` from a run's config. The launcher refuses to overwrite a populated adapter directory.

## Prepare and train the distilled recipe

Create your own held-out review cases first, using `prepare-fresh-eval-v2` and `build-rating-review --select-only`; inspect their options with `--help`. The article's original 47 case contexts are private.

```bash
uv run python scripts/run_v3.py prepare --input-dir chats \
  --rating-cases artifacts/rating_v1/cases.jsonl
```

Pass `--exclude-conversation CONTACT_SLUG` once per excluded chat. The original experiment excluded two predominantly Hungarian chats; this public copy has no hardcoded exclusions.

The following commands **send selected contexts and historical examples to OpenAI** using the named teacher model and `store=False`. They need `OPENAI_API_KEY` in `.env` and incur API usage:

```bash
uv run python scripts/run_v3.py distill --split train --model gpt-6-luna
uv run python scripts/run_v3.py distill --split valid --model gpt-6-luna
uv run python scripts/run_v3.py export --tokenizer models/gemma-4-12B-it-4bit \
  --output-dir artifacts/mlx_data_v3_gemma4
uv run rolisz-bot train --config training/gemma4_12b_v3_distill.yaml
uv run python scripts/run_v3.py generate --cases artifacts/v3/eval47_dated.jsonl \
  --model models/gemma-4-12B-it-4bit --adapter adapters/gemma4-12b-v3-distill \
  --output artifacts/v3/student_replies.jsonl
```

The teacher name records the original experiment. If it is unavailable in your account, select an available model with `--model`; that changes the experiment. Legacy filenames such as `eval47_dated.jsonl` are retained even when your case count differs.

For Gemma 31B, download `mlx-community/gemma-4-31b-it-4bit` to `models/gemma-4-31b-it-4bit`. The historical run reused the patched 12B canonical template:

```bash
uv run python scripts/patch_chat_template.py models/gemma-4-31b-it-4bit \
  --family gemma --reference-template models/gemma-4-12B-it-4bit/chat_template.jinja --verify
uv run python scripts/run_v3.py export --tokenizer models/gemma-4-31b-it-4bit \
  --output-dir artifacts/mlx_data_v3_gemma4_31b
uv run rolisz-bot train --config training/gemma4_31b_v3_distill.yaml
```

## Evaluation and optional live integration

The CLI includes `evaluate-fixed-context`, `evaluate-local-fewshot`, `build-rating-review`, `sample-replies`, and `build-tick-review`. [The experiment map](docs/EXPERIMENTS.md) describes their roles. Hosted generation requires an API key; local generation requires downloaded models.

The code also includes a macOS WhatsApp watcher and draft logger (`rolisz-bot live --help`). It is optional and has no controlled quality result in the article. Its reply mode and profile-generation source are separate settings. Importing the package or running tests does not open the user's WhatsApp database.

## Tests

```bash
uv run --extra training python -m unittest discover -s tests -v
python3 scripts/summarize_results.py --check
```

Tests use synthetic fixtures and mocked model calls. One test runs a temporary localhost HTTP server. The downloaded-model template check is separate and runs only when `patch_chat_template.py --verify` is explicitly requested.

## License

The project code uses the [MIT license](LICENSE). Downloaded models retain their publishers' licenses.
