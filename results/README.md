# Evaluation records and reported results

These files contain ratings and sample statistics, without conversation text, original case hashes, timestamps, contact names, or live-use data. IDs such as `case_001` are fresh anonymous labels shared across the related reviews.

## Main scores

| Review | Source | Would send |
|---|---|---:|
| First 60-case review | Real replies | 54/60 |
| First 60-case review | Luna | 54/60, plus one with edits |
| First 60-case review | Gemma 12B raw-history batch 1 | 19/60 |
| First 60-case review | Gemma 12B raw-history batch 8 | 10/60 |
| Second 60-case review | Luna / real replies | 53/60 each |
| Second 60-case review | Qwen3.8 27B five-shot | 37/60 |
| Later 47-case review | Real replies | 46/47 |
| Later 47-case review | Luna, reused output | 37/47 |
| Later 47-case review | Gemma 12B distilled | 35/47, plus one with edits |
| Later 47-case review | Qwen, reused output | 32/47, plus three with edits |
| Separate 47-case review | Gemma 31B distilled | 31/47 |

## What the records establish

`rating_v*.json` preserves the send/edit/no judgments. `bestof8.json` preserves each anonymous case's sendable sample indices, per-sample generation settings, log-probabilities, token/character counts, and within-case duplicate groups. It contains no sample text. Together these support independent recomputation of the tables and picker scores.

`training_runs.json` contains tracked runtime, iteration count, final logged validation loss, and framework peak memory. `dataset_statistics.json` contains corpus/filter counts. `experiment_statistics.json` retains selected measurements and early preference totals from the historical notes, with their provenance category. Those historical values are not new calculations from distributed checkpoints.

Run `python3 scripts/summarize_results.py --check` from the repository root to verify `summary.json`.

## Evaluation limits

Roland supplied all human judgments. The sixty cases were quota-sampled across chats. The forty-seven cases are a repeatedly reviewed subset excluding two predominantly Hungarian chats, with expanded dated context. The same real targets were retained.

Luna and Qwen outputs in the later review were reused from the shorter original contexts, rather than regenerated. Gemma 31B was judged in a separate single-source review. These settings prevent a fully controlled teacher/student or size comparison.

The early 24-case pairwise modes reused cases and revealed sources after each mode. They measure preference over the historical reply, whereas the later reviews measure independent sendability. Missing vote exports for some early modes mean those totals come from the historical log.

Best-of-eight's 48/60 is a perfect-selection ceiling on the generated sample set. Likelihood selection reached 31/60; frequency selection with a mean-log-probability tie-breaker reached 32/60. These are selection scores on the same samples, not new generation runs.

The public records support arithmetic verification. They cannot establish whether the private replies deserved their ratings, or reproduce generation without the original conversations and adapters.
