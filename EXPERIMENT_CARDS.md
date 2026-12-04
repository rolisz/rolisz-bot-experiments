# WhatsApp model experiment cards

## Shared setup

The source corpus contained 180,906 messages across twelve WhatsApp conversations in Romanian, Hungarian, and English. Training, validation, and test sessions were split chronologically within each chat.

Local models used 4-bit weights and MLX on an M4 Max. Fine-tuning used LoRA, which trains small adapters while leaving the underlying model weights frozen. Training loss covered the target reply only. Reported training times include the run's validation overhead.

Two evaluation formats appear below:

- **Pairwise preference:** choose the model reply or the real historical reply. The early 24 cases were reused across review modes, weakening blinding.
- **Sendability:** rate each reply independently as would send, would send with edits, or would not send. “Sendable” counts only would send. Sources were hidden in the multi-source reviews; Roland was the sole rater.

The 60-case and 47-case results describe different evaluation populations and should remain separate. The 47 cases revisit historical moments from the 60-case suite, with longer dated context and two predominantly Hungarian chats excluded.

## Main experiment cards

### Qwen3.5 4B Base

**Question:** Can a small base model learn my WhatsApp voice directly from my messages?

**Setup:** Approximately 23,000 training examples; LoRA rank 8 on eight layers; batch size 1; 512-token sequences. Approximately 12,000 cumulative training steps, with a lower learning rate for the continuation. No retrieved examples at inference.

**Result:** Outputs remained incoherent, with language mixing and jumbled sentences. The run was abandoned without a sendability score.

**Takeaway:** This base-model training recipe did not produce a usable conversational model.

### GPT-6 Luna with examples in the prompt

**Question:** How far can a stronger model get without any fine-tuning?

**Setup:** Five retrieved examples of past exchanges from the same chat, followed by the conversation to continue. Historical examples were selected by local lexical retrieval. Luna ran through the API with low reasoning effort and `store=False`.

**Result:** **54/60 replies were sendable**, plus one with edits. The real historical replies also scored **54/60** in that review; both passed in fifty of the same cases.

**Takeaway:** Prompting established a strong baseline. Matching the real replies' sendable count did not mean reproducing the exact messages or their off-screen knowledge.

### Qwen3.5 4B Instruct

**Question:** Does starting from a conversational model improve the fine-tune?

**Setup:** Approximately 23,000 training examples; 10,000 steps; LoRA rank 8 on eight layers; batch size 1; learning rate 1e-5; 512-token sequences. No retrieved examples at inference.

**Result:** The model was preferred over the real reply in **9/24 pairwise comparisons**. It often produced generic acknowledgements and sometimes used the wrong language.

**Takeaway:** More conversational than the failed base run, but still limited. This exploratory preference score is not a sendability rate.

### Gemma 4 E4B Instruct

**Question:** Does another small instruction-tuned model work better with a similar recipe?

**Setup:** Approximately 23,000 training examples; 10,000 steps; LoRA rank 8 on eight layers; batch size 1; learning rate 1e-5; 512-token sequences.

**Result:** The model was preferred in **14/24 pairwise comparisons**. A later check found that training used thinking mode while generation used non-thinking mode.

**Takeaway:** The exploratory result looked better than Qwen's 9/24, but the template mismatch and reused evaluation cases prevent a clean model comparison.

### Luna with cross-chat life context

**Question:** Do recent conversations elsewhere help the model know what is happening in my life?

**Setup:** The same five-shot approach, plus up to 300 messages from other chats over the preceding 72 hours and the current timestamp. Messages at or after the target minute were excluded. Twenty-four cases, each arm compared separately with the real reply.

**Result:** Chat-only Luna was preferred in **24/24 cases**; Luna with background in **22/24**. Input tokens increased from **115,176 to 298,506**, or **2.59×**.

**Takeaway:** The raw background dump did not demonstrate a gain. This was not a direct head-to-head test of the two Luna replies or a test of concise memory summaries.

### Gemma 4 12B on filtered chat history

**Question:** Can a larger model and a better data recipe produce useful local replies?

**Setup:** **25,852 examples**, with contact/time headers, media placeholders, delay and length filters, and conversation/repeated-reply caps. LoRA rank 16 on all layers; batch size 1; learning rate 1e-5; 1,024-token sequences; approximately one epoch. Training took **13.2 hours**. The thinking-template mismatch was patched.

**Result:** At temperature 1.0, **19/60 replies were sendable**. At temperature 0.7, median output length on 300 cases was **7.5 characters**, versus **22** for the real replies.

**Takeaway:** Replies became coherent but often collapsed into short acknowledgements. Falling validation loss did not establish usefulness.

### Batch size at equal examples seen

**Question:** Does a larger batch change behavior even when validation loss barely changes?

**Setup:** Gemma 12B on the same filtered history. Compare batch 1 after **2,000 steps** with batch 8 after **250 steps**: 2,000 examples seen in each run. Learning rates were 1e-5 and 2e-5 respectively; outputs were sampled at temperature 1.0 on the same 300 cases.

**Result:** Fixed-slice validation losses were **3.444 versus 3.430**. Median reply length was **13 versus 21 characters**, with a real-reply median of **22**.

**Takeaway:** Nearly identical loss hid substantially different output lengths. Batch size and learning rate changed together; human quality was not separately rated at these checkpoints.

### A full epoch at batch size 8

**Question:** Does matching my reply-length distribution improve sendability?

**Setup:** The same **25,852 examples** and Gemma 12B; LoRA rank 16 on all layers; batch size 8; learning rate 2e-5; 3,232 steps, approximately one epoch. Training took **20.2 hours**. The 60-case human review used temperature 1.0 for both batch settings.

**Result:** Median length on 300 cases matched the real **22 characters**, but only **10/60 replies were sendable**, versus **19/60** for batch 1. Both models passed in just three cases.

**Takeaway:** Matching lengths did not buy quality. The review found broken language and invented words among the longer outputs.

### Lower-temperature sampling

**Question:** Are generation settings contributing to the fine-tune's poor replies?

**Setup:** The batch-1 Gemma 12B fine-tune generated four replies per case at temperature **1.0 / top-p 1.0**, and four at **0.7 / top-p 0.9**, across sixty cases. Every sendable option was marked by the human reviewer.

**Result:** **40/240 samples (16.7%)** were sendable at the higher settings, versus **85/240 (35.4%)** at the lower settings. At least one of the four replies passed in **26/60 versus 45/60 cases**.

**Takeaway:** Lower-temperature/top-p sampling helped substantially in this review. Temperature and top-p changed together.

### Best of eight and automatic selection

**Question:** Can generating several replies rescue the raw-history fine-tune?

**Setup:** Eight samples from the batch-1 Gemma 12B per case, mixing the two sampling settings above. Duplicates were merged for review. The initial decision rule was to shelve this route if the perfect-picker ceiling stayed below roughly 60%.

**Result:** At least one reply was sendable in **48/60 cases (80%)**. Selecting by model likelihood reached **31/60**; selecting the most repeated reply, with mean-likelihood tie-breaking, reached **32/60**. Only **7/60 cases** had a sendable option longer than thirty characters.

**Takeaway:** The ceiling cleared the initial gate, but practical selection remained weaker and the acceptable outputs were mostly acknowledgements.

### Qwen3.8 27B with five-shot prompting

**Question:** Can a stronger local model work without fine-tuning?

**Setup:** No training. Five same-chat examples, using the same retrieved IDs as Luna. Non-thinking generation; temperature 0.7, top-p 0.8, top-k 20. Sixty cases with shuffled Qwen, Luna, and real replies.

**Result:** **37/60 replies were sendable**, versus **53/60** for Luna in that review. Luna passed every case Qwen passed, plus sixteen more. English and Romanian looked stronger than Hungarian. Long prompts made cases take approximately **4–100 seconds**.

**Takeaway:** Few-shot prompting also worked on a local model. This run outscored the raw-history fine-tunes, though the models, prompts, and sampling differed.

### Gemma 4 12B with distilled targets

**Question:** Does training on cleaner, more answerable replies improve the local model?

**Setup:** **2,962 examples: 2,436 Luna targets and 526 selected real replies**. Excluded two predominantly Hungarian chats; carried dated context across session boundaries; filtered weak-context examples. Luna generated targets with five historical examples, while the student trained and ran without those examples. LoRA rank 16 on all layers; batch size 4; learning rate 1e-5; approximately two epochs in **5.9 hours**. Evaluation used temperature 0.7, top-p 0.9, min-p 0.05.

**Result:** **35/47 replies were sendable (74.5%)**, plus one with edits. **Luna scored 37/47 (78.7%) in the same review.** Its replies were reused from the earlier, shorter contexts rather than regenerated with the student's expanded context. The earlier raw-history batch-1 model scored **16/47 (34.0%)** at these historical moments. Median student output length was **37 characters**.

**Takeaway:** The complete recipe gained nineteen sendable cases. Distillation, language scope, filtering, context, and sampling changed together, so their individual contributions remain unresolved.

### Gemma 4 31B with the same distilled data

**Question:** Does scaling the student improve the distilled fine-tune?

**Setup:** The same **2,962 examples**. LoRA rank 8 on all layers; learning rate 3e-6; batch size 2 with gradient accumulation of 2; 1,480 micro-batches, approximately one epoch. Training took **6.7 hours**. Evaluation used the same sampling settings as the 12B student.

**Result:** **31/47 replies were sendable (66.0%)**, versus **35/47 (74.5%)** for 12B. In the largest chat, the scores were **6/15 versus 10/15**; other chats tied in aggregate at **25/32**.

**Takeaway:** This larger-model run did not improve the result. It used different rank, learning rate, and training duration; its separate single-source review also differed from the 12B review.

## Optional technical experiment cards

### Learning rate and training stability

**Question:** Was the initial Gemma 12B learning rate too high?

**Setup:** The filtered-history recipe initially used learning rate **5e-5**. After it diverged, two **400-step** runs compared **1e-5** and **2e-5**, with batch size 1 and LoRA rank 16.

**Result:** The original run generated padding tokens and fragments by step 1,000. The lower-rate tests ended at validation losses **3.33 versus 3.50**, with cleaner samples at 1e-5.

**Takeaway:** The full run was restarted at 1e-5. A promising short smoke loss had been misread as successful learning; generated samples exposed the failure.

### Batch size and gradient checkpointing

**Question:** Which settings improve local training throughput within memory limits?

**Setup:** Short Gemma 12B benchmarks with rank-16 LoRA on all layers, followed by a stress test on long examples. Gradient checkpointing trades additional computation for lower memory use.

**Result:** Batch 1 processed **0.50 examples/s with checkpointing** and **0.70 without**. Batches 4 and 8 with checkpointing reached **0.45 and 0.43 examples/s**. Batch 16 with checkpointing ran out of memory on the stress test.

**Takeaway:** Larger batches did not improve throughput here. Removing checkpointing was faster at batch 1, while larger batches required it to fit.

### Qwen3.8 27B fine-tuning attempt

**Question:** Can the local Qwen prompting baseline also be trained on the distilled dataset?

**Setup:** MLX LoRA smoke run using batch size 1 and rank 8, after checking prompt-mask alignment.

**Result:** Backpropagation through the model's DeltaNet layers stalled at approximately **one token/s**, and the run ran out of memory at step five. No completed adapter or sendability result followed.

**Takeaway:** Training feasibility blocked this experiment in the local stack; the successful inference baseline does not imply that fine-tuning was practical.

### Qwen3.8 27B with dated context and thinking

**Question:** Does giving Qwen the improved context and a reasoning budget help?

**Setup:** Forty-seven dated cases; five retrieved examples; thinking enabled with low reasoning effort; a **384-token generation cap**.

**Result:** Generation completed for all 47 cases, but some outputs exhausted the token cap mid-thought. This run was not given a human sendability score.

**Takeaway:** It remained an unrated experiment and does not replace the earlier Qwen result in the comparisons.

## Evaluation cards

### Auditing the missing conversation context

**Setup:** After human review flagged examples with little usable context, count how often the six-hour session cutoff left only one preceding turn.

**Result:** This affected **4,698/25,852 training examples (18.2%)**, **61/300 fresh evaluation cases**, and **15/60 rated cases**.

**What changed:** The next data recipe retained up to twelve turns across session boundaries and included dates. Its quality improvement also involved new targets, filtering, language scope, and sampling, so this fix has no isolated sendability score.

### Changing the evaluation question

**Setup:** Replaced pairwise preference with independent ratings of shuffled real and generated replies: would send, with edits, or would not send. The first absolute review covered **60 cases and four sources**, for **240 judgments**.

**Result:** Real replies and Luna each passed **54/60**. Gemma 12B batch 1 passed **19/60**; batch 8 passed **10/60**. Only one judgment used the with-edits category.

**What changed:** The question became whether a reply was independently usable, rather than whether it beat a particular alternative.

### Repeating the human ratings

**Setup:** The same sixty real replies and Luna replies appeared again in the later review alongside Qwen 27B.

**Result:** Exact categorical agreement was **57/60 for real replies** and **56/60 for Luna**. The rerated sendable counts were **53/60 for each source**, versus 54/60 previously.

**What changed:** The repeat exposed ordinary judgment variability. These counts do not establish a universal error margin or a significance threshold for other comparisons.

## Code and results

- [Experiment configurations and command map](docs/EXPERIMENTS.md)
- [Training configurations](training/)
- [Source code](src/rolisz_bot/)
- [Anonymous results and evaluation methodology](results/README.md)
- [Template fixes](patches/README.md)

