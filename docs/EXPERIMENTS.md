# Experiment configurations and commands

The cards give the narrative results; this map identifies the implementation. Flags and command-specific options are available through `uv run rolisz-bot COMMAND --help`.

| Experiment | Preserved configuration or command | Result |
|---|---|---|
| Qwen3.5 4B Base | `qwen35_base_smoke.yaml`, `qwen35_base_iteration1.yaml`, `qwen35_base_iteration2_10k.yaml` | Qualitatively incoherent; abandoned |
| Luna five-shot | `evaluate`, `evaluate-fixed-context`, `evaluate-luna-cases`; `evaluation.py`, `context_eval.py`, `retrieval.py` | First absolute review: 54/60 send; later dated review: 37/47 |
| Qwen3.5 4B Instruct | `qwen35_instruct_10k.yaml` | Preferred in 9/24 exploratory comparisons |
| Gemma 4 E4B | `gemma4_e4b_it_10k.yaml` | Preferred in 14/24 exploratory comparisons; template mismatch |
| Luna plus life context | `evaluate-fixed-context`; `life_context.py` | 22/24 preferred, versus 24/24 chat-only; 2.59× input tokens |
| Gemma 12B raw-history epoch | `gemma4_12b_v2_epoch.yaml` | 19/60 send, temperature 1.0 |
| Equal-exposure batch comparison | `gemma4_12b_v2_b8_lr2e-5.yaml`; compare the full batch-1 run at step 2,000 | Median lengths 13/21, losses 3.444/3.430 |
| Full batch-8 epoch | `gemma4_12b_v2_b8_epoch.yaml` | 10/60 send, temperature 1.0 |
| Sampling and best of eight | `sample-replies`, `build-tick-review`; `best_of_n.py` | Perfect choice 48/60; likelihood choice 31/60 |
| Qwen3.8 27B five-shot | `evaluate-local-fewshot`; `local_fewshot.py` | 37/60 send |
| Distilled Gemma 12B | `scripts/run_v3.py`; `gemma4_12b_v3_distill.yaml` | 35/47 send |
| Distilled Gemma 31B | `scripts/run_v3.py`; `gemma4_31b_v3_distill.yaml` | 31/47 send |
| Learning-rate diagnostics | `gemma4_12b_v2_smoke.yaml`, `gemma4_12b_v2_lr1e-5.yaml`, `gemma4_12b_v2_lr2e-5.yaml` | 5e-5 failed; 1e-5 and 2e-5 short checks completed |
| Qwen3.8 27B fine-tuning attempt | `qwen38_27b_v3_smoke.yaml` | DeltaNet backward stall and out-of-memory failure |
| Qwen dated low-thinking baseline | `v3_pipeline.run_qwen_thinking_baseline()` | 47 outputs; some capped mid-thought; not human-rated |

All YAML files live in [training](../training/). All Python modules above live in [src/rolisz_bot](../src/rolisz_bot/). [Anonymous results](../results/README.md) distinguish saved votes from historical log totals.

## Model paths

| Local directory | Original checkpoint |
|---|---|
| `Qwen3.5-4B-Base-4bit` | `Qwen/Qwen3.5-4B-Base`, converted to 4-bit MLX |
| `Qwen3.5-4B-4bit` | `Qwen/Qwen3.5-4B`, converted to 4-bit MLX |
| `gemma-4-E4B-it-4bit` | `google/gemma-4-E4B-it`, converted to 4-bit MLX |
| `gemma-4-12B-it-4bit` | `google/gemma-4-12B-it`, converted to 4-bit MLX |
| `Qwen3.8-27B-4bit` | `mlx-community/Qwen3.8-27B-4bit` |
| `gemma-4-31b-it-4bit` | `mlx-community/gemma-4-31b-it-4bit` |

Paths are relative to `models/`. The configs retain their original capitalization.

## Historical configs and fresh runs

The Qwen Base configs resume historical intermediate adapters that are not distributed. They record the sequence of runs rather than being standalone fresh-run recipes. To start a new run, remove `resume_adapter_file`, set an unused adapter path, and choose a training duration. That produces a new experiment, not the original checkpoint state.

The full failed 5e-5 Gemma epoch config was overwritten during the original work; the preserved smoke configuration records that learning rate. Throughput measurements and fixed-slice loss curves are retained as aggregate historical observations in `results/experiment_statistics.json`.

The 12B v3 file's stale three-epoch comments have been corrected to two epochs. No executable training hyperparameters were changed. For 31B, 1,480 iterations are micro-batches of two examples, accumulated in pairs: roughly one pass through 2,962 examples and 740 optimizer updates.
