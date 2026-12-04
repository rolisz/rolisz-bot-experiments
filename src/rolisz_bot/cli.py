from __future__ import annotations

import argparse
import json
import logging
import os
import re
from datetime import datetime
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from dotenv import load_dotenv
from openai import OpenAI

from .adapter_review import generate_adapter_review
from .dataset import SYSTEM_PROMPT, prepare_dataset
from .checkpoint_review import generate_checkpoint_review
from .context_eval import run_fixed_context_evaluation, run_luna_on_cases
from .evaluation import run_evaluation
from .fixed_eval import prepare_fixed_eval
from .mlx_data import prepare_mlx_data
from .mlx_v2 import prepare_fixed_eval_v2, prepare_fresh_eval_v2, prepare_mlx_v2
from .prompt_builder import build_interactive_prompt
from .retrieval import build_prompt, context_text, load_training_records, retrieve
from .review_app import build_review_app_data


LOGGER = logging.getLogger(__name__)


def discover_input_paths(input_dir: Path) -> list[Path]:
    """Find WhatsApp text exports in both flat and extracted export folders."""
    return sorted(path for path in input_dir.rglob("*.txt") if path.is_file())


class ReviewAppHandler(SimpleHTTPRequestHandler):
    def __init__(
        self,
        *args: object,
        directory: str,
        training_records: list[dict[str, object]],
        model: str,
        reasoning_effort: str,
        retrieval_examples: int,
        **kwargs: object,
    ) -> None:
        self.training_records = training_records
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.retrieval_examples = retrieval_examples
        super().__init__(*args, directory=directory, **kwargs)  # type: ignore[arg-type]

    ratings_dir = Path("artifacts/reviews")

    def _ratings_path(self, set_id: object) -> Path:
        if not isinstance(set_id, str) or not re.fullmatch(r"[a-z0-9_-]{1,64}", set_id):
            raise ValueError("Invalid rating set id.")
        return self.ratings_dir / f"{set_id}.json"

    def do_GET(self) -> None:  # noqa: N802 - stdlib handler contract
        parsed = urlparse(self.path)
        if parsed.path != "/api/ratings":
            super().do_GET()
            return
        try:
            path = self._ratings_path(parse_qs(parsed.query).get("setId", [""])[0])
            if not path.exists():
                self._write_json({"error": "No saved ratings yet."}, status=404)
                return
            self._write_json(json.loads(path.read_text(encoding="utf-8")))
        except ValueError as exc:
            self._write_json({"error": str(exc)}, status=400)

    def _save_ratings(self) -> None:
        request = self._read_json(max_bytes=2_000_000)
        path = self._ratings_path(request.get("setId"))
        record = {
            "setId": request["setId"],
            "updatedAt": datetime.now().isoformat(timespec="seconds"),
            "ratings": request.get("ratings", {}),
            "notes": request.get("notes", {}),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write then rename, so a crash mid-write never leaves a truncated ratings file.
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
        self._write_json({"saved": True})

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler contract
        path = urlparse(self.path).path
        if path == "/api/ratings":
            try:
                self._save_ratings()
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                self._write_json({"error": str(exc)}, status=400)
            except OSError:
                LOGGER.exception("Saving ratings failed")
                self._write_json({"error": "Could not write the ratings file."}, status=500)
            return
        if path not in {"/api/prompt", "/api/generate"}:
            self.send_error(404)
            return
        try:
            request = self._read_json()
            prompt = build_interactive_prompt(
                records=self.training_records,
                query=str(request.get("query", "")),
                conversation=str(request.get("conversation", "")),
                limit=int(request.get("limit", self.retrieval_examples)),
            )
            if path == "/api/generate":
                prompt.update(self._generate(prompt))
            self._write_json(prompt)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._write_json({"error": str(exc)}, status=400)
        except Exception as exc:
            LOGGER.exception("Prompt-builder request failed")
            self._write_json({"error": f"Generation failed: {exc}"}, status=502)

    def _read_json(self, max_bytes: int = 100_000) -> dict[str, object]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > max_bytes:
            raise ValueError("Invalid request size.")
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Request body must be a JSON object.")
        return payload

    def _generate(self, prompt: dict[str, object]) -> dict[str, object]:
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY is missing from .env.")
        messages = prompt.get("messages", [])
        if not isinstance(messages, list):
            raise ValueError("Could not build the model prompt.")
        client = OpenAI(timeout=90.0, max_retries=3)
        response = client.responses.create(
            model=self.model,
            instructions=SYSTEM_PROMPT,
            input=messages[1:],  # type: ignore[arg-type]
            reasoning={"effort": self.reasoning_effort},  # type: ignore[arg-type]
            max_output_tokens=256,
            store=False,
        )
        usage = response.usage
        return {
            "reply": response.output_text.strip(),
            "model": self.model,
            "usage": {
                "inputTokens": getattr(usage, "input_tokens", 0),
                "outputTokens": getattr(usage, "output_tokens", 0),
            },
        }

    def _write_json(self, payload: dict[str, object], status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rolisz-bot", description="Prepare and inspect Roland's WhatsApp style dataset."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="Parse exports and build datasets.")
    prepare.add_argument("--input-dir", type=Path, default=Path("."))
    prepare.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    prepare.add_argument("--self-name", default="Roland Szabo")
    prepare.add_argument("--context-turns", type=int, default=12)
    prepare.add_argument("--session-hours", type=float, default=6.0)
    prepare.add_argument("--validation-fraction", type=float, default=0.15)
    prepare.add_argument("--test-fraction", type=float, default=0.0)
    prepare.add_argument(
        "--media-placeholders",
        action="store_true",
        help="Show omitted media and calls as [media]/[call] turns instead of dropping them.",
    )

    mlx_v2 = commands.add_parser(
        "prepare-mlx-v2",
        help="Export the v2 training set: chat header, caps and filters, token-fitted.",
    )
    mlx_v2.add_argument("--examples", type=Path, default=Path("artifacts/v2/examples.jsonl"))
    mlx_v2.add_argument("--output-dir", type=Path, default=Path("artifacts/mlx_data_v2"))
    mlx_v2.add_argument("--tokenizer", default="models/gemma-4-12B-it-4bit")
    mlx_v2.add_argument("--max-seq-length", type=int, default=1024)
    mlx_v2.add_argument("--max-delay-seconds", type=float, default=3_600)
    mlx_v2.add_argument("--dominance-ratio", type=float, default=2.0)
    mlx_v2.add_argument("--identical-reply-cap", type=int, default=100)

    fixed_v2 = commands.add_parser(
        "prepare-fixed-eval-v2", help="Rebuild the 24 fixed test cases in the v2 format."
    )
    fixed_v2.add_argument(
        "--cases", type=Path, default=Path("artifacts/fixed_eval_instruct/cases.jsonl")
    )
    fixed_v2.add_argument("--examples", type=Path, default=Path("artifacts/v2/examples.jsonl"))
    fixed_v2.add_argument("--output-dir", type=Path, default=Path("artifacts/fixed_eval_v2"))
    fixed_v2.add_argument("--tokenizer", default="models/gemma-4-12B-it-4bit")
    fixed_v2.add_argument("--max-seq-length", type=int, default=1024)

    fresh_v2 = commands.add_parser(
        "prepare-fresh-eval-v2",
        help="Sample unseen test cases in the v2 format, excluding the fixed set.",
    )
    fresh_v2.add_argument("--examples", type=Path, default=Path("artifacts/v2/examples.jsonl"))
    fresh_v2.add_argument(
        "--exclude", type=Path, nargs="*", default=[Path("artifacts/fixed_eval_v2/cases.jsonl")]
    )
    fresh_v2.add_argument("--output-dir", type=Path, default=Path("artifacts/fresh_eval_v2"))
    fresh_v2.add_argument("--tokenizer", default="models/gemma-4-12B-it-4bit")
    fresh_v2.add_argument("--count", type=int, default=300)
    fresh_v2.add_argument("--seed", type=int, default=0)
    fresh_v2.add_argument("--max-seq-length", type=int, default=1024)

    prepare_mlx = commands.add_parser(
        "prepare-mlx", help="Token-fit the capped dataset for MLX-LM training."
    )
    prepare_mlx.add_argument("--source-dir", type=Path, default=Path("artifacts"))
    prepare_mlx.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/mlx_data")
    )
    prepare_mlx.add_argument(
        "--tokenizer", default="models/Qwen3.5-4B-Base-4bit"
    )
    prepare_mlx.add_argument("--max-seq-length", type=int, default=512)
    prepare_mlx.add_argument(
        "--include-system-prompt",
        action="store_true",
        help="Keep the natural-language system instruction (off for the base model).",
    )

    fixed_eval = commands.add_parser(
        "prepare-fixed-eval", help="Build a deterministic final-test checkpoint set."
    )
    fixed_eval.add_argument(
        "--examples", type=Path, default=Path("artifacts/examples.jsonl")
    )
    fixed_eval.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/fixed_eval")
    )
    fixed_eval.add_argument(
        "--tokenizer", default="models/Qwen3.5-4B-Base-4bit"
    )
    fixed_eval.add_argument("--max-seq-length", type=int, default=512)
    fixed_eval.add_argument(
        "--include-system-prompt",
        action="store_true",
        help="Keep the natural-language style instruction in evaluation records.",
    )

    checkpoint_review = commands.add_parser(
        "generate-checkpoint-review", help="Generate a blind comparison for two MLX adapters."
    )
    checkpoint_review.add_argument(
        "--cases", type=Path, default=Path("artifacts/fixed_eval/cases.jsonl")
    )
    checkpoint_review.add_argument(
        "--output", type=Path, default=Path("artifacts/checkpoint_tournament.jsonl")
    )
    checkpoint_review.add_argument(
        "--model", default="models/Qwen3.5-4B-Base-4bit"
    )
    checkpoint_review.add_argument("--candidate-one-label", required=True)
    checkpoint_review.add_argument("--candidate-one-adapter", required=True)
    checkpoint_review.add_argument("--candidate-two-label", required=True)
    checkpoint_review.add_argument("--candidate-two-adapter", required=True)
    checkpoint_review.add_argument("--max-tokens", type=int, default=96)
    checkpoint_review.add_argument("--temperature", type=float, default=0.7)
    checkpoint_review.add_argument("--top-p", type=float, default=0.9)

    adapter_review = commands.add_parser(
        "generate-adapter-review", help="Generate a blind adapter-versus-human review set."
    )
    adapter_review.add_argument(
        "--cases", type=Path, default=Path("artifacts/fixed_eval_instruct/cases.jsonl")
    )
    adapter_review.add_argument(
        "--output", type=Path, default=Path("artifacts/qwen35_instruct_review.jsonl")
    )
    adapter_review.add_argument("--model", default="models/Qwen3.5-4B-4bit")
    adapter_review.add_argument("--adapter", required=True)
    adapter_review.add_argument("--model-label", default="Qwen3.5-4B fine-tuned")
    adapter_review.add_argument("--max-tokens", type=int, default=96)
    adapter_review.add_argument("--temperature", type=float, default=0.7)
    adapter_review.add_argument("--top-p", type=float, default=0.9)
    adapter_review.add_argument(
        "--keep-exact-matches",
        action="store_true",
        help="Keep replies identical to the real one (for length/distribution analysis).",
    )

    for name, help_text in (
        ("retrieve", "Show similar historical reply examples."),
        ("prompt", "Print a few-shot chat prompt as JSON."),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--data", type=Path, default=Path("artifacts/examples.jsonl"))
        command.add_argument("--query", required=True)
        command.add_argument("--conversation")
        command.add_argument("--limit", type=int, default=5)

    evaluate = commands.add_parser(
        "evaluate", help="Run a retrieval baseline against held-out replies."
    )
    evaluate.add_argument("--data", type=Path, default=Path("artifacts/examples.jsonl"))
    evaluate.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    evaluate.add_argument("--env-file", type=Path, default=Path(".env"))
    evaluate.add_argument("--model", default="gpt-6-luna")
    evaluate.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium", "high", "xhigh", "max"),
        default="low",
    )
    evaluate.add_argument("--per-conversation", type=int, default=5)
    evaluate.add_argument("--retrieval-examples", type=int, default=5)
    evaluate.add_argument("--max-output-tokens", type=int, default=256)
    evaluate.add_argument("--workers", type=int, default=4)
    evaluate.add_argument(
        "--sampling-mode", choices=("recent", "history"), default="recent"
    )
    evaluate.add_argument("--artifact-stem", default="luna_baseline")

    fixed_context = commands.add_parser(
        "evaluate-fixed-context",
        help="Run Luna on the fixed final-test cases with and without cross-chat life context.",
    )
    fixed_context.add_argument(
        "--cases", type=Path, default=Path("artifacts/fixed_eval_instruct/cases.jsonl")
    )
    fixed_context.add_argument("--data", type=Path, default=Path("artifacts/examples.jsonl"))
    fixed_context.add_argument("--input-dir", type=Path, default=Path("chats"))
    fixed_context.add_argument("--self-name", default="Roland Szabo")
    fixed_context.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    fixed_context.add_argument("--env-file", type=Path, default=Path(".env"))
    fixed_context.add_argument("--model", default="gpt-6-luna")
    fixed_context.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium", "high", "xhigh", "max"),
        default="low",
    )
    fixed_context.add_argument("--retrieval-examples", type=int, default=5)
    fixed_context.add_argument("--window-hours", type=float, default=72)
    fixed_context.add_argument("--max-output-tokens", type=int, default=256)
    fixed_context.add_argument("--workers", type=int, default=4)
    fixed_context.add_argument("--artifact-stem", default="luna_fixed")

    luna_cases = commands.add_parser(
        "evaluate-luna-cases", help="Generate Luna replies (chat-only few-shots) for a case file."
    )
    luna_cases.add_argument("--cases", type=Path, required=True)
    luna_cases.add_argument("--data", type=Path, default=Path("artifacts/v2/examples.jsonl"))
    luna_cases.add_argument("--output", type=Path, required=True)
    luna_cases.add_argument("--env-file", type=Path, default=Path(".env"))
    luna_cases.add_argument("--model", default="gpt-6-luna")
    luna_cases.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium", "high", "xhigh", "max"),
        default="low",
    )
    luna_cases.add_argument("--retrieval-examples", type=int, default=5)
    luna_cases.add_argument("--max-output-tokens", type=int, default=256)
    luna_cases.add_argument("--workers", type=int, default=4)

    rating = commands.add_parser(
        "build-rating-review",
        help="Pick fresh cases and build the blind multi-reply rating page data.",
    )
    rating.add_argument("--cases", type=Path, default=Path("artifacts/fresh_eval_v2/cases.jsonl"))
    rating.add_argument("--set-dir", type=Path, default=Path("artifacts/rating_v1"))
    rating.add_argument("--count", type=int, default=60)
    rating.add_argument("--seed", type=int, default=0)
    rating.add_argument(
        "--reply",
        action="append",
        default=[],
        metavar="SOURCE=PATH",
        help="A model's replies for the full case file; repeat per source.",
    )
    rating.add_argument("--select-only", action="store_true")
    rating.add_argument("--app-dir", type=Path, default=Path("review_app"))

    sample = commands.add_parser(
        "sample-replies",
        help="Sample several adapter replies per case, with log-probabilities, for best-of-n review.",
    )
    sample.add_argument("--cases", type=Path, default=Path("artifacts/rating_v1/cases.jsonl"))
    sample.add_argument("--output", type=Path, required=True)
    sample.add_argument("--model", default="models/gemma-4-12B-it-4bit")
    sample.add_argument("--adapter", required=True)
    sample.add_argument("--max-tokens", type=int, default=96)

    local = commands.add_parser(
        "evaluate-local-fewshot",
        help="Answer a case file with a local MLX model using Luna's few-shot prompt.",
    )
    local.add_argument("--cases", type=Path, default=Path("artifacts/rating_v1/cases.jsonl"))
    local.add_argument("--data", type=Path, default=Path("artifacts/v2/examples.jsonl"))
    local.add_argument("--output", type=Path, required=True)
    local.add_argument("--model", required=True)
    local.add_argument("--model-label", required=True)
    local.add_argument("--retrieval-examples", type=int, default=5)
    local.add_argument("--temperature", type=float, default=0.7)

    tick = commands.add_parser(
        "build-tick-review",
        help="Build the tick-every-sendable-reply page data from sampled replies.",
    )
    tick.add_argument("--cases", type=Path, default=Path("artifacts/rating_v1/cases.jsonl"))
    tick.add_argument("--samples", type=Path, required=True)
    tick.add_argument("--set-id", default="bestof8_v1")
    tick.add_argument("--app-dir", type=Path, default=Path("review_app"))

    train = commands.add_parser(
        "train",
        help="Run mlx-lm LoRA training from a config, with W&B group, tags and notes.",
    )
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--env-file", type=Path, default=Path(".env"))

    app = commands.add_parser(
        "build-review-app", help="Build private browser data for the blind review app."
    )
    app.add_argument(
        "--history-results", type=Path, default=Path("artifacts/luna_history.jsonl")
    )
    app.add_argument(
        "--recent-results", type=Path, default=Path("artifacts/luna_baseline.jsonl")
    )
    app.add_argument("--app-dir", type=Path, default=Path("review_app"))
    app.add_argument(
        "--checkpoint-results",
        type=Path,
        default=Path("artifacts/checkpoint_tournament.jsonl"),
    )
    app.add_argument(
        "--finetuned-results",
        type=Path,
        default=Path("artifacts/qwen35_instruct_review.jsonl"),
    )
    app.add_argument(
        "--gemma-results",
        type=Path,
        default=Path("artifacts/gemma4_e4b_it_review.jsonl"),
    )
    app.add_argument(
        "--luna-fixed-results",
        type=Path,
        default=Path("artifacts/luna_fixed_nocontext.jsonl"),
    )
    app.add_argument(
        "--luna-context-results",
        type=Path,
        default=Path("artifacts/luna_fixed_lifecontext.jsonl"),
    )

    serve = commands.add_parser("serve-review", help="Serve the local blind review app.")
    serve.add_argument("--app-dir", type=Path, default=Path("review_app"))
    serve.add_argument("--data", type=Path, default=Path("artifacts/examples.jsonl"))
    serve.add_argument("--env-file", type=Path, default=Path(".env"))
    serve.add_argument("--model", default="gpt-6-luna")
    serve.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium", "high", "xhigh", "max"),
        default="low",
    )
    serve.add_argument("--retrieval-examples", type=int, default=5)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)

    live = commands.add_parser(
        "live",
        help="Watch WhatsApp Desktop DB (read-only), notify with draft replies, and log live RLHF pairs.",
    )
    live.add_argument("--app-dir", type=Path, default=Path("review_app"))
    live.add_argument(
        "--whatsapp-db",
        type=Path,
        default=None,
        help="Path to ChatStorage.sqlite (defaults to macOS WhatsApp Desktop DB).",
    )
    live.add_argument("--rlhf-db", type=Path, default=Path("artifacts/live_rlhf.sqlite"))
    live.add_argument("--data", type=Path, default=Path("artifacts/v2/examples.jsonl"))
    live.add_argument("--env-file", type=Path, default=Path(".env"))
    live.add_argument("--luna-model", default="gpt-6-luna")
    live.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium", "high", "xhigh", "max"),
        default="low",
    )
    live.add_argument("--retrieval-examples", type=int, default=5)
    live.add_argument("--local-model", default="models/Qwen3.8-27B-4bit")
    live.add_argument("--local-adapter", default=None)
    live.add_argument("--poll-interval", type=float, default=1.5)
    live.add_argument("--debounce-seconds", type=float, default=4.0)
    live.add_argument("--no-notify", action="store_true", help="Disable macOS notifications.")
    live.add_argument("--host", default="127.0.0.1")
    live.add_argument("--port", type=int, default=8766)

    return parser


def run_prepare(args: argparse.Namespace) -> int:
    if not 0 < args.validation_fraction < 1:
        raise SystemExit("--validation-fraction must be between 0 and 1")
    if not 0 <= args.test_fraction < 1:
        raise SystemExit("--test-fraction must be between 0 and 1")
    if args.validation_fraction + args.test_fraction >= 1:
        raise SystemExit("validation and test fractions must sum to less than 1")
    if args.context_turns < 1:
        raise SystemExit("--context-turns must be at least 1")
    input_paths = discover_input_paths(args.input_dir)
    if not input_paths:
        raise SystemExit(f"No .txt files found in {args.input_dir}")
    stats, examples = prepare_dataset(
        input_paths=input_paths,
        output_dir=args.output_dir,
        self_name=args.self_name,
        context_turns=args.context_turns,
        session_hours=args.session_hours,
        validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction,
        include_media=args.media_placeholders,
    )
    train_count = sum(item.split == "train" for item in examples)
    validation_count = sum(item.split == "validation" for item in examples)
    test_count = sum(item.split == "test" for item in examples)
    print(f"Parsed {sum(item.parsed_messages for item in stats):,} messages.")
    print(
        f"Created {train_count:,} training, {validation_count:,} validation, "
        f"and {test_count:,} test examples."
    )
    print(f"Report: {args.output_dir / 'report.md'}")
    return 0


def run_prepare_mlx_v2(args: argparse.Namespace) -> int:
    report = prepare_mlx_v2(
        examples_path=args.examples,
        output_dir=args.output_dir,
        tokenizer_path=args.tokenizer,
        max_seq_length=args.max_seq_length,
        max_delay_seconds=args.max_delay_seconds,
        dominance_ratio=args.dominance_ratio,
        identical_reply_cap=args.identical_reply_cap,
    )
    print(json.dumps(report, indent=2))
    return 0


def run_prepare_fixed_eval_v2(args: argparse.Namespace) -> int:
    count = prepare_fixed_eval_v2(
        v1_cases_path=args.cases,
        examples_path=args.examples,
        output_dir=args.output_dir,
        tokenizer_path=args.tokenizer,
        max_seq_length=args.max_seq_length,
    )
    print(f"Wrote {count} fixed v2 cases to {args.output_dir}")
    return 0


def run_prepare_fresh_eval_v2(args: argparse.Namespace) -> int:
    count = prepare_fresh_eval_v2(
        examples_path=args.examples,
        exclude_paths=args.exclude,
        output_dir=args.output_dir,
        tokenizer_path=args.tokenizer,
        count=args.count,
        seed=args.seed,
        max_seq_length=args.max_seq_length,
    )
    print(f"Wrote {count} fresh v2 cases to {args.output_dir}")
    return 0


def run_prepare_mlx(args: argparse.Namespace) -> int:
    if args.max_seq_length < 64:
        raise SystemExit("--max-seq-length must be at least 64")
    report = prepare_mlx_data(
        source_dir=args.source_dir,
        output_dir=args.output_dir,
        tokenizer_path=args.tokenizer,
        max_seq_length=args.max_seq_length,
        include_system_prompt=args.include_system_prompt,
    )
    for split, stats in report.items():
        print(
            f"{split}: kept {stats['kept']:,}, trimmed {stats['trimmed']:,}, "
            f"skipped {stats['skipped']:,}"
        )
    return 0


def run_prepare_fixed_eval(args: argparse.Namespace) -> int:
    report = prepare_fixed_eval(
        examples_path=args.examples,
        output_dir=args.output_dir,
        tokenizer_path=args.tokenizer,
        max_seq_length=args.max_seq_length,
        include_system_prompt=args.include_system_prompt,
    )
    print(
        f"Prepared {report['cases']} fixed cases across "
        f"{report['conversations']} conversations: {args.output_dir}"
    )
    return 0


def run_generate_checkpoint_review(args: argparse.Namespace) -> int:
    results = generate_checkpoint_review(
        cases_path=args.cases,
        output_path=args.output,
        model_path=args.model,
        candidates=[
            (args.candidate_one_label, args.candidate_one_adapter),
            (args.candidate_two_label, args.candidate_two_adapter),
        ],
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    print(f"Generated {len(results)} blind checkpoint comparisons: {args.output}")
    return 0


def run_generate_adapter_review(args: argparse.Namespace) -> int:
    results, exact_matches = generate_adapter_review(
        cases_path=args.cases,
        output_path=args.output,
        model_path=args.model,
        adapter_path=args.adapter,
        model_label=args.model_label,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        keep_exact_matches=args.keep_exact_matches,
    )
    print(
        f"Generated {len(results)} blind model-versus-human comparisons; "
        f"omitted {exact_matches} exact matches: {args.output}"
    )
    return 0


def run_retrieval(args: argparse.Namespace, prompt: bool) -> int:
    records = load_training_records(args.data, args.conversation)
    matches = retrieve(records, args.query, args.limit)
    if prompt:
        print(json.dumps(build_prompt(matches, args.query), ensure_ascii=False, indent=2))
        return 0
    for index, match in enumerate(matches, start=1):
        print(f"[{index}] score={match.score:.3f} conversation={match.record.get('conversation')}")
        print(f"Context: {context_text(match.record)}")
        print(f"Roland: {match.record.get('response', '')}")
        print()
    return 0


def run_eval(args: argparse.Namespace) -> int:
    if args.per_conversation < 1 or args.retrieval_examples < 0 or args.workers < 1:
        raise SystemExit("Evaluation counts and --workers must be positive")
    results, review, report = run_evaluation(
        data_path=args.data,
        output_dir=args.output_dir,
        env_file=args.env_file,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        per_conversation=args.per_conversation,
        retrieval_examples=args.retrieval_examples,
        max_output_tokens=args.max_output_tokens,
        workers=args.workers,
        sampling_mode=args.sampling_mode,
        artifact_stem=args.artifact_stem,
    )
    print(f"Results: {results}")
    print(f"Blind review: {review}")
    print(f"Report: {report}")
    return 0


def run_fixed_context_eval(args: argparse.Namespace) -> int:
    input_paths = discover_input_paths(args.input_dir)
    if not input_paths:
        raise SystemExit(f"No .txt files found in {args.input_dir}")
    outputs = run_fixed_context_evaluation(
        cases_path=args.cases,
        examples_path=args.data,
        input_paths=input_paths,
        output_dir=args.output_dir,
        env_file=args.env_file,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        retrieval_examples=args.retrieval_examples,
        max_output_tokens=args.max_output_tokens,
        workers=args.workers,
        self_name=args.self_name,
        window_hours=args.window_hours,
        artifact_stem=args.artifact_stem,
    )
    for stem, path in outputs.items():
        print(f"{stem}: {path}")
    return 0


def run_build_rating_review(args: argparse.Namespace) -> int:
    from .rating_review import build_rating_set, select_rating_cases

    cases_path = args.set_dir / "cases.jsonl"
    if not cases_path.exists():
        with args.cases.open("r", encoding="utf-8") as handle:
            pool = [json.loads(line) for line in handle if line.strip()]
        chosen = select_rating_cases(pool, args.count, args.seed)
        args.set_dir.mkdir(parents=True, exist_ok=True)
        cases_path.write_text(
            "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in chosen),
            encoding="utf-8",
        )
        print(f"Selected {len(chosen)} cases: {cases_path}")
    if args.select_only:
        return 0
    replies = dict(item.split("=", 1) for item in args.reply)
    payload = build_rating_set(
        cases_path,
        {source: Path(path) for source, path in replies.items()},
        args.app_dir / "rating.private.js",
        set_id=args.set_dir.name,
        title="Would you send this?",
    )
    print(f"Built {len(payload['cases'])} rating cases with sources {payload['sources']}")
    return 0


def run_build_app(args: argparse.Namespace) -> int:
    output_path = args.app_dir / "data.private.js"
    payload = build_review_app_data(
        history_results_path=args.history_results,
        recent_results_path=args.recent_results,
        output_path=output_path,
        checkpoint_results_path=args.checkpoint_results,
        finetuned_results_path=args.finetuned_results,
        gemma_results_path=args.gemma_results,
        luna_fixed_results_path=args.luna_fixed_results,
        luna_context_results_path=args.luna_context_results,
    )
    modes = payload["modes"]  # type: ignore[index]
    total = sum(len(mode["cases"]) for mode in modes)
    print(f"Built {total} review cases across {len(modes)} modes: {output_path}")
    return 0


def run_serve(args: argparse.Namespace) -> int:
    app_dir = args.app_dir.resolve()
    if not (app_dir / "data.private.js").exists():
        raise SystemExit("Missing private review data; run build-review-app first")
    load_dotenv(args.env_file)
    training_records = load_training_records(args.data)
    if not training_records:
        raise SystemExit(f"No training records found in {args.data}")
    handler = partial(
        ReviewAppHandler,
        directory=str(app_dir),
        training_records=training_records,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        retrieval_examples=args.retrieval_examples,
    )
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"Review app: http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "prepare":
        return run_prepare(args)
    if args.command == "prepare-mlx-v2":
        return run_prepare_mlx_v2(args)
    if args.command == "prepare-fresh-eval-v2":
        return run_prepare_fresh_eval_v2(args)
    if args.command == "prepare-fixed-eval-v2":
        return run_prepare_fixed_eval_v2(args)
    if args.command == "prepare-mlx":
        return run_prepare_mlx(args)
    if args.command == "prepare-fixed-eval":
        return run_prepare_fixed_eval(args)
    if args.command == "generate-checkpoint-review":
        return run_generate_checkpoint_review(args)
    if args.command == "generate-adapter-review":
        return run_generate_adapter_review(args)
    if args.command == "evaluate":
        return run_eval(args)
    if args.command == "evaluate-luna-cases":
        count = run_luna_on_cases(
            cases_path=args.cases,
            examples_path=args.data,
            output_path=args.output,
            env_file=args.env_file,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
            retrieval_examples=args.retrieval_examples,
            max_output_tokens=args.max_output_tokens,
            workers=args.workers,
        )
        print(f"Wrote {count} Luna replies to {args.output}")
        return 0
    if args.command == "build-rating-review":
        return run_build_rating_review(args)
    if args.command == "sample-replies":
        from .best_of_n import generate_samples

        results = generate_samples(
            args.cases, args.output, args.model, args.adapter, max_tokens=args.max_tokens
        )
        print(f"Wrote samples for {len(results)} cases to {args.output}")
        return 0
    if args.command == "evaluate-local-fewshot":
        from .local_fewshot import run_local_fewshot

        count = run_local_fewshot(
            args.cases,
            args.data,
            args.output,
            args.model,
            args.model_label,
            retrieval_examples=args.retrieval_examples,
            temperature=args.temperature,
        )
        print(f"Wrote {count} {args.model_label} replies to {args.output}")
        return 0
    if args.command == "build-tick-review":
        from .best_of_n import build_tick_set

        payload = build_tick_set(
            args.cases, args.samples, args.app_dir / "tick.private.js", set_id=args.set_id
        )
        replies = sum(len(case["replies"]) for case in payload["cases"])
        print(f"Built {len(payload['cases'])} cases with {replies} distinct replies")
        return 0
    if args.command == "train":
        from .train import launch_training  # needs the training extra

        launch_training(args.config, args.env_file)
    if args.command == "evaluate-fixed-context":
        return run_fixed_context_eval(args)
    if args.command == "build-review-app":
        return run_build_app(args)
    if args.command == "serve-review":
        return run_serve(args)
    if args.command == "live":
        from .live_server import serve_live_assistant
        from .whatsapp_db import DEFAULT_WHATSAPP_DB

        return serve_live_assistant(
            app_dir=args.app_dir,
            whatsapp_db=args.whatsapp_db or DEFAULT_WHATSAPP_DB,
            rlhf_db=args.rlhf_db,
            examples_path=args.data,
            env_file=args.env_file,
            luna_model=args.luna_model,
            reasoning_effort=args.reasoning_effort,
            retrieval_examples=args.retrieval_examples,
            local_model=args.local_model,
            local_adapter=args.local_adapter,
            poll_interval=args.poll_interval,
            debounce_seconds=args.debounce_seconds,
            enable_notifications=not args.no_notify,
            host=args.host,
            port=args.port,
        )
    return run_retrieval(args, prompt=args.command == "prompt")


if __name__ == "__main__":
    raise SystemExit(main())

