from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv


WANDB_PROJECT = "rolisz-bot"


def wandb_environment(config: dict[str, object]) -> dict[str, str]:
    """W&B run metadata that mlx-lm's wandb.init() doesn't take, passed via env vars.

    mlx-lm names the run after the adapter folder and logs the whole config; the
    group and tags make runs of one model family easy to compare in a single project.
    """
    if config.get("report_to") != "wandb":
        return {}
    if config.get("project_name") != WANDB_PROJECT:
        raise ValueError(f"Set project_name: {WANDB_PROJECT} so all runs share one W&B project.")
    group = config.get("wandb_group")
    if not group:
        raise ValueError("Set wandb_group (e.g. the model family) in the config.")
    env = {"WANDB_RUN_GROUP": str(group)}
    tags = config.get("wandb_tags") or []
    if tags:
        env["WANDB_TAGS"] = ",".join(str(tag) for tag in tags)
    if config.get("wandb_notes"):
        env["WANDB_NOTES"] = str(config["wandb_notes"]).strip()
    return env


def launch_training(config_path: Path, env_file: Path) -> None:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    adapter_path = Path(str(config.get("adapter_path", "adapters")))
    if adapter_path.exists() and any(adapter_path.iterdir()):
        # The folder name is the W&B run name; reusing it would mix two runs.
        raise SystemExit(f"{adapter_path} already exists; remove it or pick a new adapter_path.")
    load_dotenv(env_file)
    os.environ.update(wandb_environment(config))
    command = [sys.executable, "-m", "mlx_lm", "lora", "--config", str(config_path)]
    os.execv(sys.executable, command)
