"""Apply the experiment's non-thinking alignment fix to a downloaded model."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rolisz_bot.template_patch import patch_model, verify_alignment

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model_dir", type=Path)
parser.add_argument("--family", choices=("gemma", "qwen"), required=True)
parser.add_argument("--reference-template", type=Path, help="Use a compatible downloaded canonical template (used for the 31B run).")
parser.add_argument("--verify", action="store_true", help="Check the mask through MLX's actual ChatDataset.")
args = parser.parse_args()
print("Patched" if patch_model(args.model_dir, args.family, args.reference_template) else "Already patched", args.model_dir)
if args.verify:
    verify_alignment(args.model_dir, [
        {"role": "system", "content": "Continue this fictional conversation."},
        {"role": "user", "content": "Want to walk to the park?"},
        {"role": "assistant", "content": "Sure, after lunch."},
    ])
    print("MLX prompt-mask alignment verified.")
