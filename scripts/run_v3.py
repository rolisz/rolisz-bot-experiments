"""Command wrapper around the v3 preparation, distillation and evaluation functions."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rolisz_bot.v3_pipeline import prepare_v3_corpus, distill_split_with_luna, export_mlx_v3, _v3_mlx_messages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--input-dir", type=Path, default=Path("chats"))
    p.add_argument("--output-dir", type=Path, default=Path("artifacts/v3"))
    p.add_argument("--rating-cases", type=Path, default=Path("artifacts/rating_v1/cases.jsonl"))
    p.add_argument("--exclude-conversation", action="append", default=[])
    p.add_argument("--train-count", type=int, default=3200)
    p.add_argument("--valid-count", type=int, default=240)
    p = sub.add_parser("distill")
    p.add_argument("--data-dir", type=Path, default=Path("artifacts/v3"))
    p.add_argument("--split", choices=("train", "valid"), required=True)
    p.add_argument("--model", default="gpt-6-luna")
    p.add_argument("--workers", type=int, default=12)
    p = sub.add_parser("export")
    p.add_argument("--data-dir", type=Path, default=Path("artifacts/v3"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--max-seq-length", type=int, default=1024)
    p = sub.add_parser("generate")
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--min-p", type=float, default=0.05)
    p.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare_v3_corpus(input_dir=args.input_dir, output_dir=args.output_dir,
            rating_cases_path=args.rating_cases, train_target_count=args.train_count,
            valid_target_count=args.valid_count, excluded_conversations=tuple(args.exclude_conversation))
    elif args.command == "distill":
        result = distill_split_with_luna(source_path=args.data_dir / f"distill_source_{args.split}.jsonl",
            all_examples_path=args.data_dir / "all_examples.jsonl",
            output_path=args.data_dir / f"luna_distilled_{args.split}.jsonl", model=args.model, workers=args.workers)
    elif args.command == "export":
        result = export_mlx_v3(distilled_train_path=args.data_dir / "luna_distilled_train.jsonl",
            distilled_valid_path=args.data_dir / "luna_distilled_valid.jsonl",
            eval47_path=args.data_dir / "eval47_dated.jsonl", output_dir=args.output_dir,
            tokenizer_path=args.tokenizer, max_seq_length=args.max_seq_length)
    else:
        import mlx.core as mx
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler
        from rolisz_bot.checkpoint_review import clean_generated_reply
        model, tokenizer = load(args.model, adapter_path=args.adapter)
        sampler = make_sampler(temp=args.temperature, top_p=args.top_p, min_p=args.min_p)
        records = [json.loads(line) for line in args.cases.read_text().splitlines() if line.strip()]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w") as handle:
            for case in records:
                messages = _v3_mlx_messages(case, str(case["expected"]))[:-1]
                prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                                      tokenize=False, enable_thinking=False)
                mx.random.seed(int(hashlib.sha256(case["id"].encode()).hexdigest()[:8], 16))
                reply = clean_generated_reply(generate(model, tokenizer, prompt=prompt,
                    max_tokens=args.max_tokens, sampler=sampler))
                handle.write(json.dumps({**case, "generated": reply, "model": args.model}, ensure_ascii=False) + "\n")
        result = {"generated": len(records)}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
