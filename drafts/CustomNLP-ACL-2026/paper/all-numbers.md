/AI-Learning-Gems/socratic-analysis 5 rounds
@Untitled-5 (2-413) So the current state of my experiments is this. I have run on one dataset (SummEval) and measured spearman correlation. SummEval has inputs as (machine_summary, source_news_article) pairs, with 4 tasks, each of which has scores between 1-5.
Here is a description of my experiments:


## What the Prompt Template Looks Like

The `PromptTemplate` has two parts:
- **Skeleton**: A frozen evaluation directive and output format (e.g., "You are tasked with evaluating a text summary..."). This never changes.
- **Per-task instructions**: A mutable `Dict[str, str]` mapping task names to instruction text. For SummEval with 4 tasks, this looks like:

instruction = {
    "fluency": "Rate fluency on a scale of 1-5. Consider grammar...",
    "relevance": "Rate relevance on a scale of 1-5. Consider...",
    "coherence": "Rate coherence on a scale of 1-5. Consider...",
    "consistency": "Rate consistency on a scale of 1-5. Consider...",
}

When sent to the **Task LLM**, the full prompt is rendered via `render_task_prompt(sample=...)`:

```
[skeleton]

## Instructions:
- fluency: Rate fluency on a scale of 1-5. Consider grammar...
- relevance: Rate relevance on a scale of 1-5. Consider...
- coherence: Rate coherence on a scale of 1-5. Consider...
- consistency: Rate consistency on a scale of 1-5. Consider...

## Sample:
  Source Document: [actual text]
  Summary: [actual text]

## Response:
```

The Task LLM returns a JSON with scores like `{"fluency": 4, "relevance": 3, "coherence": 5, "consistency": 2}`.

**The only thing that changes between steps is the per-task instruction text.** The skeleton, output format, and sample rendering are frozen.

---

## The 4-Step Optimization Loop (Every Step)

Each step of TextGrad runs this pipeline:

1. **Predict** — Send the current prompt + a batch of training samples to the Task LLM. Get predictions (e.g., `{"fluency": 4, "relevance": 3, ...}` per sample).

2. **Compute Loss** — An LLM-based evaluator ("Loss LLM") receives each sample's input, the Task LLM's prediction, and the ground truth. It produces **textual feedback** like: *"The model predicted fluency=4 but the correct rating is 2. The model appears to be overrating grammatically correct but semantically weak summaries."*

3. **Compute Gradient** — The "Gradient LLM" receives the full forward-pass conversation (`<LM_SYSTEM_PROMPT>` + `<LM_INPUT>` + `<LM_OUTPUT>`) plus the loss feedback in `<OBJECTIVE_FUNCTION>`. It produces **textual gradients**: suggestions for how to change the instruction text, like: *"The fluency instruction should emphasize that grammatical correctness alone is insufficient; it should also require natural word choice and sentence flow."*

4. **Optimize** — The "Optimizer LLM" receives the current instruction text in `<VARIABLE>`, concrete forward-pass examples in `<CONTEXT>`, and the gradients in `<FEEDBACK>`. It rewrites the instruction text and outputs it in `<IMPROVED_VARIABLE>` tags. The instruction dict is updated.

---

## How the Modes Differ (SSS, SSC, SCC, CCC)

The three letters stand for the strategy at each stage: **Loss / Gradient / Optimizer**. Each letter is either **S** (Separate — one call per task) or **C** (Combined — one call for all tasks jointly).

### SSS (Separate Loss, Separate Gradient, Separate Optimizer)

Every stage operates independently per task. For 4 SummEval tasks:

- **Loss**: 4 independent LLM calls. The fluency loss LLM only sees fluency predictions and ground truths. It cannot reason about cross-task interactions.
- **Gradient**: 4 independent LLM calls. The fluency gradient LLM sees only `render_instructions(task_filter="fluency")` — it sees a single-task view of the prompt, not the full multi-task prompt. Its `<LM_OUTPUT>` shows only fluency scores.
- **Optimizer**: 4 independent LLM calls. Each call rewrites one task's instruction in isolation. The fluency optimizer doesn't know what the coherence optimizer is doing.

**Result**: Each task's instruction evolves independently. There is zero cross-task coordination. If the fluency instruction bloats and crowds out coherence, nobody notices.

### SSC (Separate Loss, Separate Gradient, Combined Optimizer) — Default

- **Loss**: 4 independent calls (same as SSS).
- **Gradient**: 4 independent calls (same as SSS). Each gradient LLM sees a single-task filtered view.
- **Optimizer**: **1 combined call**. The optimizer sees ALL 4 tasks' instructions in `<VARIABLE>`, ALL 4 tasks' gradients concatenated in `<FEEDBACK>`, and must produce a coherent updated dict of all instructions simultaneously.

**Result**: Each task gets its own specific loss evaluation and its own specific gradient. But the optimizer sees the full picture and can coordinate — e.g., if both fluency and coherence gradients suggest similar changes, the optimizer can apply them consistently. If one instruction is growing too long, the optimizer can balance.

### SCC (Separate Loss, Combined Gradient, Combined Optimizer)

- **Loss**: 4 independent calls.
- **Gradient**: **1 combined call**. The gradient LLM sees `render_instructions()` (ALL tasks), the full multi-task `<LM_OUTPUT>` (all tasks' predictions), and ALL tasks' textual feedback aggregated into a single `<OBJECTIVE_FUNCTION>`. It can reason about cross-task interactions in the gradient itself.
- **Optimizer**: 1 combined call (same as SSC).

**Result**: The gradient LLM can identify things like "the fluency instruction is too strict, which is also causing coherence to be over-penalized" — cross-task awareness at the gradient level. Trades per-task gradient specificity for holistic reasoning.

### CCC (Combined Loss, Combined Gradient, Combined Optimizer)

- **Loss**: **1 combined call**. The loss LLM sees ALL tasks' predictions and ground truths simultaneously. It produces holistic feedback like: *"Relevance is overestimated while coherence is correctly rated — the model may be conflating these dimensions."*
- **Gradient**: 1 combined call.
- **Optimizer**: 1 combined call.

**Result**: Maximum cross-task awareness at every stage. Every LLM call sees the full multi-task picture. The downside: with 4-5 tasks in a single prompt, each call must reason about more information, which may dilute per-task specificity.

---

## Single-Task Runs

Each single-task run optimizes **only one task's instruction** in complete isolation. For SummEval with `task=fluency`:

- The `PromptTemplate` still has the skeleton, but only the fluency instruction is being optimized
- Only `pred_fluency` is produced — the other tasks are not predicted at all
- The loss, gradient, and optimizer all operate on fluency alone
- The run uses the CCC mode (though with 1 task, all modes are equivalent)

The "Single" column in the plot **composites** results from 4 (or 5) separate runs — the fluency line comes from the fluency-only run, the coherence line from the coherence-only run, etc. This represents the **upper bound of per-task optimization**: what each task could achieve if it had the entire prompt and optimizer's attention to itself. It serves as a reference to measure how much multi-task optimization sacrifices per-task performance.

---

## Validation Gate: val=mae vs val=none

After each optimization step produces a candidate new prompt, the **validation gate** decides whether to accept or reject it.

### val=mae

The candidate prompt is evaluated on a held-out validation batch (100 samples from the training set). The Task LLM makes predictions with the new prompt, and MAE (Mean Absolute Error) is computed programmatically (no LLM) for each task. The scores are direction-normalized and averaged across tasks. If the new prompt's average validation MAE is **not worse** than the current best (`new_score >= current_score`), the update is accepted. Otherwise, the prompt is rolled back to the previous version.

This acts as a safety net: it prevents accepting prompt rewrites that look good in the textual gradient but actually degrade prediction accuracy. The downside is that each validation check requires a full forward pass through the Task LLM on 100 samples (expensive), and the gate metric (MAE) may not align with the metric you ultimately care about (e.g., Spearman).

### val=none

The validation gate is **disabled**. Every candidate prompt is accepted unconditionally. The optimizer's rewrite is always applied, regardless of whether it improves or degrades actual prediction quality.

This is faster (no validation forward pass) and allows the optimizer to explore more freely. The risk: bad updates compound. If step 3's rewrite subtly degrades coherence, step 4 builds on that degraded prompt, and by step 8 the coherence instruction may have drifted far from anything useful. With `val=mae`, step 3's bad rewrite would be rejected and the prompt would stay at step 2's version.

---

## What Changes at Each Step (Concrete Example)

Suppose we're running **SSC val=none** on SummEval. At step 0 the instructions are:

```
fluency: "Rate the fluency of the summary on a scale of 1-5."
relevance: "Rate the relevance of the summary on a scale of 1-5."
coherence: "Rate the coherence of the summary on a scale of 1-5."
consistency: "Rate the consistency of the summary on a scale of 1-5."
```

**Step 1:**
1. Task LLM predicts on a batch of 1 sample using these instructions
2. Loss LLM evaluates fluency prediction separately, coherence separately, etc. → 4 textual feedbacks
3. Gradient LLM computes gradient for fluency (seeing only fluency instruction + fluency prediction), separately for each task → 4 textual gradients
4. Optimizer LLM sees ALL 4 instructions + ALL 4 gradients, rewrites them:

```
fluency: "Rate the fluency of the summary on a scale of 1-5, considering
          grammar, word choice, and natural sentence flow. Do not conflate
          grammatical correctness with overall quality."
relevance: "Rate the relevance on a scale of 1-5. Focus on whether the
            summary captures the key information from the source."
coherence: [unchanged or slightly modified]
consistency: [unchanged or slightly modified]
```

5. Since `val=none`, the new prompt is accepted unconditionally.
6. Step 2 starts with these updated instructions.

Each subsequent step refines the instructions further, building on the previous version. With `val=mae`, step 5 would include an extra check: run the Task LLM on 100 validation samples with the candidate prompt, compute MAE, and only keep the new instructions if MAE didn't get worse.
```
Here are the results tables (all values are means across 3 runs). 
Wear the hat of a critical reviewer and do 5 rounds of of detailed debate where you consider each angle...how do my results relate in terms of the previous papers? What contradicts, what supports, what extends? Forget what you know about the papers and re-read them with a fresh eye: CARO, RRD, MAPGD, Melcer et al., GPO, TextResNet, MORL-Prompt, MOPO. 

I also calculated the hypervolume indicator where in each step I consider my Pareto set as the union of all the prompts upto that step. So for example if I was on step uh four then I would have the prompt uh the scores from the prompt on step zero, step one, step two and step three and then at at the end of step four I'd have the fourth prompt also. So I would have like five prompts in that Pareto set. So my hypervolume indicator is over steps a sort of increasing metric where more and more uh I'm adding one prompt in each step, which could be good or could be bad. you know if that prompt which is aired is dominated by another prompt then it's not going to increase the hypervolume at all. 
```
# TextGrad SummEval Report

This report shows per-step summaries for `SpearmanCorrelation` and `OffByOne` across `val=none` and `val=mae` runs.

`avg_spearman_mean` is the mean Spearman score at a given step after first averaging across the 4 tasks within each run, and then averaging those run-level averages across all discovered runs for that table.

`avg_spearman_std` is the standard deviation of those run-level average Spearman scores across all discovered runs at that same step.

Here, `N` means the number of discovered runs for the current configuration block.

So concretely, for one step:

1. In each run, compute the average Spearman across `fluency`, `relevance`, `coherence`, and `consistency`.
2. Take those `N` run-level averages.
3. `avg_spearman_mean` = mean of those N numbers.
4. `avg_spearman_std` = std of those `N` numbers.

It is not:
- the average of per-task standard deviations
- the standard deviation across samples inside a run
- the standard deviation across tasks

It is specifically cross-run variability of the run-level task-averaged Spearman.

# val=none

## Single val=none

Runs: [1, 2, 3]

`†` marks the best `avg_spearman_mean` within this table.

| Step | fluency_spearman_mean | fluency_spearman_std | fluency_ob1_mean | fluency_ob1_std | relevance_spearman_mean | relevance_spearman_std | relevance_ob1_mean | relevance_ob1_std | coherence_spearman_mean | coherence_spearman_std | coherence_ob1_mean | coherence_ob1_std | consistency_spearman_mean | consistency_spearman_std | consistency_ob1_mean | consistency_ob1_std | avg_spearman_mean | avg_spearman_std | avg_ob1_mean | avg_ob1_std | HVI_spearman | HVI_ob1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.3683 | 0.0028 | 0.7688 | 0.0036 | 0.1995 | 0.0128 | 0.6694 | 0.0052 | 0.2683 | 0.0115 | 0.6910 | 0.0012 | 0.2396 | 0.0045 | 0.4368 | 0.0060 | 0.2689 | 0.0050 | 0.6415 | 0.0023 | — | — |
| 1 | 0.3106 | 0.0432 | 0.9417 | 0.0108 | 0.1533 | 0.0369 | 0.7215 | 0.0430 | 0.3107 | 0.0148 | 0.6993 | 0.0397 | 0.3336 | 0.0274 | 0.8993 | 0.0094 | 0.2770 | 0.0155 | 0.8155 | 0.0171 | — | — |
| 2 | 0.2581 | 0.0758 | 0.9396 | 0.0146 | 0.1394 | 0.0398 | 0.7618 | 0.0309 | 0.2715 | 0.0075 | 0.7028 | 0.0542 | 0.2770 | 0.0542 | 0.8861 | 0.0295 | 0.2365 | 0.0306 | 0.8226 | 0.0141 | — | — |
| 3 | 0.2461 | 0.0393 | 0.9285 | 0.0250 | 0.1294 | 0.0150 | 0.7674 | 0.0740 | 0.2651 | 0.0558 | 0.7146 | 0.0596 | 0.2795 | 0.0238 | 0.8931 | 0.0213 | 0.2300 | 0.0175 | 0.8259 | 0.0302 | — | — |
| 4 | 0.2647 | 0.1225 | 0.9215 | 0.0332 | 0.1245 | 0.0230 | 0.7875 | 0.0526 | 0.3015 | 0.0082 | 0.7431 | 0.0373 | 0.3259 | 0.0350 | 0.9021 | 0.0063 | 0.2542 | 0.0298 | 0.8385 | 0.0189 | — | — |
| 5 | 0.2973 | 0.0270 | 0.9368 | 0.0244 | 0.1757 | 0.0048 | 0.7868 | 0.0678 | 0.3085 | 0.0465 | 0.7167 | 0.0325 | 0.3527 | 0.0679 | 0.9000 | 0.0075 | 0.2836† | 0.0155 | 0.8351 | 0.0091 | — | — |
| 6 | 0.2656 | 0.0699 | 0.9431 | 0.0105 | 0.1191 | 0.0272 | 0.8125 | 0.0532 | 0.3071 | 0.0462 | 0.7368 | 0.0182 | 0.3078 | 0.0529 | 0.8854 | 0.0095 | 0.2499 | 0.0274 | 0.8444 | 0.0141 | — | — |
| 7 | 0.2316 | 0.0539 | 0.9361 | 0.0206 | 0.1408 | 0.0238 | 0.7951 | 0.0493 | 0.2848 | 0.0352 | 0.6549 | 0.1370 | 0.3000 | 0.0019 | 0.8896 | 0.0144 | 0.2393 | 0.0167 | 0.8189 | 0.0267 | — | — |
| 8 | 0.2145 | 0.0610 | 0.9229 | 0.0083 | 0.1088 | 0.0287 | 0.7653 | 0.0301 | 0.2882 | 0.0075 | 0.6924 | 0.0595 | 0.2590 | 0.0424 | 0.8875 | 0.0163 | 0.2176 | 0.0099 | 0.8170 | 0.0069 | — | — |
| 9 | 0.2178 | 0.0329 | 0.9194 | 0.0159 | 0.1446 | 0.0430 | 0.7646 | 0.0675 | 0.2642 | 0.0328 | 0.6701 | 0.0682 | 0.2597 | 0.0583 | 0.8722 | 0.0301 | 0.2216 | 0.0264 | 0.8066 | 0.0103 | — | — |
| 10 | 0.1801 | 0.1034 | 0.8979 | 0.0185 | 0.1607 | 0.0140 | 0.7806 | 0.0588 | 0.2892 | 0.0256 | 0.7181 | 0.0428 | 0.2685 | 0.0621 | 0.8736 | 0.0260 | 0.2246 | 0.0170 | 0.8175 | 0.0115 | — | — |
| 11 | 0.3273 | 0.0965 | 0.8993 | 0.0064 | 0.1591 | 0.0352 | 0.7292 | 0.0861 | 0.2956 | 0.0447 | 0.6694 | 0.1205 | 0.2569 | 0.0097 | 0.8785 | 0.0319 | 0.2597 | 0.0303 | 0.7941 | 0.0068 | — | — |
| 12 | 0.2865 | 0.0925 | 0.8972 | 0.0159 | 0.1484 | 0.0367 | 0.7375 | 0.0890 | 0.2953 | 0.0847 | 0.6562 | 0.0961 | 0.2334 | 0.0291 | 0.8757 | 0.0241 | 0.2409 | 0.0505 | 0.7917 | 0.0122 | — | — |

## SSS val=none

Runs: [1, 2, 3]

`†` marks the best `avg_spearman_mean` within this table.

| Step | fluency_spearman_mean | fluency_spearman_std | fluency_ob1_mean | fluency_ob1_std | relevance_spearman_mean | relevance_spearman_std | relevance_ob1_mean | relevance_ob1_std | coherence_spearman_mean | coherence_spearman_std | coherence_ob1_mean | coherence_ob1_std | consistency_spearman_mean | consistency_spearman_std | consistency_ob1_mean | consistency_ob1_std | avg_spearman_mean | avg_spearman_std | avg_ob1_mean | avg_ob1_std | HVI_spearman | HVI_ob1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.3706 | 0.0047 | 0.9187 | 0.0000 | 0.2144 | 0.0098 | 0.6910 | 0.0043 | 0.2971 | 0.0056 | 0.6132 | 0.0012 | 0.2501 | 0.0057 | 0.7840 | 0.0073 | 0.2831† | 0.0039 | 0.7517 | 0.0025 | 2.6990 | 0.3052 |
| 1 | 0.3814 | 0.0424 | 0.8917 | 0.0075 | 0.1653 | 0.0121 | 0.7375 | 0.0584 | 0.1873 | 0.0476 | 0.4729 | 0.0083 | 0.2416 | 0.0121 | 0.8889 | 0.0073 | 0.2439 | 0.0249 | 0.7477 | 0.0156 | 2.7174 | 0.3532 |
| 2 | 0.3461 | 0.0121 | 0.9014 | 0.0079 | 0.2029 | 0.0410 | 0.7410 | 0.0796 | 0.2466 | 0.0840 | 0.5007 | 0.0249 | 0.2116 | 0.0527 | 0.8597 | 0.0223 | 0.2518 | 0.0465 | 0.7507 | 0.0226 | 2.7174 | 0.3573 |
| 3 | 0.2736 | 0.0697 | 0.9125 | 0.0335 | 0.1680 | 0.0265 | 0.7111 | 0.0847 | 0.1924 | 0.0244 | 0.5514 | 0.1119 | 0.2328 | 0.0425 | 0.8063 | 0.1281 | 0.2167 | 0.0213 | 0.7453 | 0.0271 | 2.7174 | 0.3589 |
| 4 | 0.3185 | 0.0244 | 0.9167 | 0.0445 | 0.0842 | 0.0620 | 0.6792 | 0.0471 | 0.2210 | 0.0514 | 0.5743 | 0.1653 | 0.2210 | 0.0205 | 0.8958 | 0.0137 | 0.2112 | 0.0112 | 0.7665 | 0.0650 | 2.7174 | 0.3666 |
| 5 | 0.2817 | 0.0681 | 0.9236 | 0.0346 | 0.1682 | 0.0342 | 0.7104 | 0.0867 | 0.2226 | 0.0254 | 0.5833 | 0.1344 | 0.1981 | 0.0949 | 0.8931 | 0.0032 | 0.2176 | 0.0161 | 0.7776 | 0.0643 | 2.7174 | 0.3699 |
| 6 | 0.2378 | 0.0670 | 0.9326 | 0.0428 | 0.1897 | 0.0400 | 0.7639 | 0.1167 | 0.2312 | 0.0506 | 0.6299 | 0.1433 | 0.2421 | 0.0234 | 0.9000 | 0.0062 | 0.2252 | 0.0106 | 0.8066 | 0.0770 | 2.7174 | 0.4039 |
| 7 | 0.2620 | 0.0488 | 0.9465 | 0.0229 | 0.2076 | 0.0640 | 0.7493 | 0.0330 | 0.2845 | 0.0517 | 0.6326 | 0.0836 | 0.2411 | 0.0571 | 0.8882 | 0.0202 | 0.2488 | 0.0443 | 0.8042 | 0.0324 | 2.7174 | 0.4114 |
| 8 | 0.3111 | 0.0120 | 0.9521 | 0.0146 | 0.2223 | 0.0469 | 0.7896 | 0.0923 | 0.2785 | 0.0258 | 0.6757 | 0.0748 | 0.3063 | 0.0337 | 0.8465 | 0.0607 | 0.2796 | 0.0162 | 0.8160 | 0.0520 | 2.8491 | 0.4543 |
| 9 | 0.3025 | 0.0315 | 0.9354 | 0.0272 | 0.2213 | 0.0272 | 0.7146 | 0.0201 | 0.2765 | 0.0246 | 0.5715 | 0.0388 | 0.2689 | 0.0634 | 0.8007 | 0.1265 | 0.2673 | 0.0197 | 0.7556 | 0.0146 | 2.8491 | 0.4543 |
| 10 | 0.2777 | 0.0355 | 0.9250 | 0.0146 | 0.2178 | 0.0532 | 0.7188 | 0.0377 | 0.2846 | 0.0628 | 0.6014 | 0.0971 | 0.2324 | 0.0257 | 0.8785 | 0.0182 | 0.2531 | 0.0014 | 0.7809 | 0.0308 | 2.8491 | 0.4543 |
| 11 | 0.3156 | 0.0124 | 0.9125 | 0.0205 | 0.2057 | 0.0191 | 0.6826 | 0.0469 | 0.2588 | 0.0742 | 0.5528 | 0.0774 | 0.2498 | 0.0119 | 0.8458 | 0.0830 | 0.2575 | 0.0226 | 0.7484 | 0.0271 | 2.8491 | 0.4543 |
| 12 | 0.3076 | 0.0385 | 0.9076 | 0.0175 | 0.2309 | 0.0749 | 0.7042 | 0.0710 | 0.2579 | 0.0695 | 0.5528 | 0.0784 | 0.2372 | 0.0406 | 0.8549 | 0.0747 | 0.2584 | 0.0522 | 0.7549 | 0.0391 | 2.8666 | 0.4543 |

## SSC val=none

Runs: [1, 2, 3]

`†` marks the best `avg_spearman_mean` within this table.

| Step | fluency_spearman_mean | fluency_spearman_std | fluency_ob1_mean | fluency_ob1_std | relevance_spearman_mean | relevance_spearman_std | relevance_ob1_mean | relevance_ob1_std | coherence_spearman_mean | coherence_spearman_std | coherence_ob1_mean | coherence_ob1_std | consistency_spearman_mean | consistency_spearman_std | consistency_ob1_mean | consistency_ob1_std | avg_spearman_mean | avg_spearman_std | avg_ob1_mean | avg_ob1_std | HVI_spearman | HVI_ob1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.3642 | 0.0113 | 0.9167 | 0.0063 | 0.2076 | 0.0049 | 0.6882 | 0.0024 | 0.3065 | 0.0089 | 0.6160 | 0.0043 | 0.2543 | 0.0065 | 0.7889 | 0.0032 | 0.2832 | 0.0051 | 0.7524 | 0.0023 | 2.6997 | 0.3065 |
| 1 | 0.3519 | 0.0495 | 0.9111 | 0.0098 | 0.1967 | 0.0113 | 0.7667 | 0.0457 | 0.2522 | 0.0304 | 0.5049 | 0.0118 | 0.2826 | 0.0259 | 0.8722 | 0.0249 | 0.2709 | 0.0152 | 0.7637 | 0.0076 | 2.7571 | 0.3644 |
| 2 | 0.3318 | 0.0188 | 0.9333 | 0.0095 | 0.2210 | 0.0172 | 0.7819 | 0.0337 | 0.3333 | 0.0119 | 0.5903 | 0.0139 | 0.2765 | 0.0460 | 0.7986 | 0.0142 | 0.2906† | 0.0148 | 0.7760 | 0.0144 | 2.8448 | 0.3828 |
| 3 | 0.3022 | 0.0296 | 0.9139 | 0.0084 | 0.1966 | 0.0109 | 0.7410 | 0.0275 | 0.2843 | 0.0483 | 0.5326 | 0.0103 | 0.2230 | 0.0364 | 0.8285 | 0.0446 | 0.2515 | 0.0303 | 0.7540 | 0.0194 | 2.8448 | 0.3834 |
| 4 | 0.3004 | 0.0130 | 0.9056 | 0.0103 | 0.1150 | 0.0328 | 0.7472 | 0.0417 | 0.2353 | 0.0533 | 0.5181 | 0.0067 | 0.1447 | 0.0451 | 0.7924 | 0.0999 | 0.1988 | 0.0304 | 0.7408 | 0.0334 | 2.8448 | 0.3834 |
| 5 | 0.3086 | 0.0062 | 0.9181 | 0.0148 | 0.1513 | 0.0451 | 0.7417 | 0.0543 | 0.2527 | 0.0566 | 0.5535 | 0.0496 | 0.1665 | 0.0850 | 0.7562 | 0.0205 | 0.2198 | 0.0464 | 0.7424 | 0.0337 | 2.8448 | 0.3834 |
| 6 | 0.3228 | 0.0329 | 0.9118 | 0.0151 | 0.1253 | 0.0308 | 0.7417 | 0.0363 | 0.2259 | 0.0487 | 0.5285 | 0.0586 | 0.1722 | 0.0927 | 0.8319 | 0.0748 | 0.2116 | 0.0384 | 0.7535 | 0.0410 | 2.8448 | 0.3834 |
| 7 | 0.3074 | 0.0360 | 0.9014 | 0.0012 | 0.1121 | 0.0163 | 0.7257 | 0.0510 | 0.1599 | 0.0228 | 0.4986 | 0.0189 | 0.1572 | 0.0518 | 0.7931 | 0.1185 | 0.1841 | 0.0061 | 0.7297 | 0.0302 | 2.8448 | 0.3834 |
| 8 | 0.3478 | 0.0654 | 0.9049 | 0.0103 | 0.0706 | 0.0388 | 0.7153 | 0.0237 | 0.2028 | 0.0649 | 0.5097 | 0.0359 | 0.1448 | 0.0127 | 0.8250 | 0.0634 | 0.1915 | 0.0259 | 0.7387 | 0.0055 | 2.8448 | 0.3834 |
| 9 | 0.3300 | 0.0133 | 0.9062 | 0.0110 | 0.1125 | 0.0473 | 0.7125 | 0.0366 | 0.2295 | 0.0512 | 0.5208 | 0.0434 | 0.1708 | 0.0062 | 0.8444 | 0.0405 | 0.2107 | 0.0195 | 0.7460 | 0.0045 | 2.8448 | 0.3836 |
| 10 | 0.3286 | 0.0492 | 0.9104 | 0.0165 | 0.1167 | 0.0690 | 0.7257 | 0.0510 | 0.2119 | 0.0806 | 0.5250 | 0.0560 | 0.2037 | 0.0033 | 0.8715 | 0.0156 | 0.2152 | 0.0303 | 0.7582 | 0.0198 | 2.8448 | 0.3840 |
| 11 | 0.3117 | 0.0330 | 0.8979 | 0.0146 | 0.1291 | 0.0200 | 0.7007 | 0.0521 | 0.1950 | 0.0479 | 0.4979 | 0.0273 | 0.1972 | 0.0438 | 0.8764 | 0.0202 | 0.2082 | 0.0215 | 0.7432 | 0.0153 | 2.8448 | 0.3853 |
| 12 | 0.3160 | 0.0328 | 0.9056 | 0.0096 | 0.1671 | 0.0370 | 0.7229 | 0.0701 | 0.1985 | 0.0520 | 0.5028 | 0.0142 | 0.2227 | 0.0496 | 0.8812 | 0.0217 | 0.2261 | 0.0345 | 0.7531 | 0.0116 | 2.8448 | 0.3869 |

## SCC val=none

Runs: [1, 2, 3]

`†` marks the best `avg_spearman_mean` within this table.

| Step | fluency_spearman_mean | fluency_spearman_std | fluency_ob1_mean | fluency_ob1_std | relevance_spearman_mean | relevance_spearman_std | relevance_ob1_mean | relevance_ob1_std | coherence_spearman_mean | coherence_spearman_std | coherence_ob1_mean | coherence_ob1_std | consistency_spearman_mean | consistency_spearman_std | consistency_ob1_mean | consistency_ob1_std | avg_spearman_mean | avg_spearman_std | avg_ob1_mean | avg_ob1_std | HVI_spearman | HVI_ob1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.3712 | 0.0056 | 0.9201 | 0.0064 | 0.2085 | 0.0020 | 0.6875 | 0.0000 | 0.2967 | 0.0082 | 0.6111 | 0.0073 | 0.2528 | 0.0070 | 0.7882 | 0.0032 | 0.2823† | 0.0039 | 0.7517 | 0.0026 | 2.6920 | 0.3047 |
| 1 | 0.3312 | 0.0716 | 0.8958 | 0.0146 | 0.1192 | 0.0371 | 0.7785 | 0.0287 | 0.1774 | 0.0554 | 0.4806 | 0.0214 | 0.2010 | 0.0472 | 0.8882 | 0.0032 | 0.2072 | 0.0476 | 0.7608 | 0.0115 | 2.6920 | 0.3691 |
| 2 | 0.3775 | 0.0440 | 0.9035 | 0.0115 | 0.1537 | 0.0380 | 0.7208 | 0.0091 | 0.2295 | 0.0306 | 0.5028 | 0.0084 | 0.2850 | 0.0283 | 0.8847 | 0.0094 | 0.2614 | 0.0336 | 0.7530 | 0.0047 | 2.7660 | 0.3714 |
| 3 | 0.3850 | 0.0272 | 0.8986 | 0.0012 | 0.1784 | 0.0436 | 0.7389 | 0.0912 | 0.2121 | 0.0227 | 0.5500 | 0.1105 | 0.2306 | 0.0624 | 0.8882 | 0.0079 | 0.2515 | 0.0118 | 0.7689 | 0.0501 | 2.7794 | 0.3766 |
| 4 | 0.3625 | 0.0146 | 0.8924 | 0.0052 | 0.1727 | 0.0355 | 0.7493 | 0.0791 | 0.2468 | 0.0176 | 0.5333 | 0.0518 | 0.1867 | 0.0266 | 0.8882 | 0.0032 | 0.2422 | 0.0022 | 0.7658 | 0.0294 | 2.7794 | 0.3770 |
| 5 | 0.3276 | 0.0097 | 0.9271 | 0.0225 | 0.2008 | 0.0358 | 0.7715 | 0.0855 | 0.2848 | 0.0104 | 0.6063 | 0.1252 | 0.2356 | 0.0592 | 0.8451 | 0.0464 | 0.2622 | 0.0187 | 0.7875 | 0.0596 | 2.7794 | 0.3880 |
| 6 | 0.3094 | 0.0557 | 0.9174 | 0.0230 | 0.1706 | 0.0311 | 0.7653 | 0.0734 | 0.2250 | 0.0633 | 0.5486 | 0.0838 | 0.2073 | 0.0854 | 0.8625 | 0.0180 | 0.2281 | 0.0336 | 0.7734 | 0.0415 | 2.7794 | 0.3881 |
| 7 | 0.3138 | 0.0640 | 0.9215 | 0.0283 | 0.1668 | 0.0431 | 0.7396 | 0.0729 | 0.2862 | 0.0602 | 0.6035 | 0.1091 | 0.2421 | 0.0918 | 0.8292 | 0.0522 | 0.2522 | 0.0429 | 0.7734 | 0.0476 | 2.7794 | 0.3881 |
| 8 | 0.3543 | 0.0901 | 0.9194 | 0.0241 | 0.1477 | 0.0498 | 0.7215 | 0.0879 | 0.2108 | 0.0390 | 0.5736 | 0.1004 | 0.2145 | 0.0551 | 0.8424 | 0.0252 | 0.2318 | 0.0243 | 0.7642 | 0.0473 | 2.7794 | 0.3881 |
| 9 | 0.3387 | 0.0432 | 0.9014 | 0.0094 | 0.1361 | 0.0601 | 0.7451 | 0.1053 | 0.2220 | 0.0561 | 0.5563 | 0.0524 | 0.1580 | 0.0074 | 0.8569 | 0.0265 | 0.2137 | 0.0179 | 0.7649 | 0.0451 | 2.7794 | 0.3882 |
| 10 | 0.3450 | 0.0435 | 0.9007 | 0.0162 | 0.1161 | 0.0481 | 0.7354 | 0.0846 | 0.1580 | 0.0491 | 0.5729 | 0.0927 | 0.1514 | 0.0384 | 0.8625 | 0.0240 | 0.1927 | 0.0090 | 0.7679 | 0.0469 | 2.7794 | 0.3884 |
| 11 | 0.3210 | 0.0676 | 0.8993 | 0.0173 | 0.1423 | 0.0403 | 0.7375 | 0.0702 | 0.1879 | 0.0211 | 0.5660 | 0.0941 | 0.1709 | 0.0576 | 0.8764 | 0.0127 | 0.2056 | 0.0355 | 0.7698 | 0.0411 | 2.7794 | 0.3885 |
| 12 | 0.3278 | 0.0505 | 0.8979 | 0.0217 | 0.1616 | 0.0337 | 0.7715 | 0.0746 | 0.1553 | 0.0791 | 0.6007 | 0.0697 | 0.1634 | 0.0218 | 0.8576 | 0.0175 | 0.2021 | 0.0407 | 0.7819 | 0.0314 | 2.7794 | 0.3888 |

## CCC val=none

Runs: [1, 2, 3]

`†` marks the best `avg_spearman_mean` within this table.

| Step | fluency_spearman_mean | fluency_spearman_std | fluency_ob1_mean | fluency_ob1_std | relevance_spearman_mean | relevance_spearman_std | relevance_ob1_mean | relevance_ob1_std | coherence_spearman_mean | coherence_spearman_std | coherence_ob1_mean | coherence_ob1_std | consistency_spearman_mean | consistency_spearman_std | consistency_ob1_mean | consistency_ob1_std | avg_spearman_mean | avg_spearman_std | avg_ob1_mean | avg_ob1_std | HVI_spearman | HVI_ob1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.3781 | 0.0024 | 0.9201 | 0.0032 | 0.2084 | 0.0023 | 0.6889 | 0.0012 | 0.2995 | 0.0078 | 0.6125 | 0.0000 | 0.2603 | 0.0182 | 0.7861 | 0.0052 | 0.2866† | 0.0075 | 0.7519 | 0.0008 | 2.7275 | 0.3052 |
| 1 | 0.3645 | 0.0245 | 0.9014 | 0.0120 | 0.1896 | 0.0157 | 0.7736 | 0.0419 | 0.2526 | 0.0151 | 0.5132 | 0.0194 | 0.2635 | 0.0052 | 0.8660 | 0.0265 | 0.2675 | 0.0079 | 0.7635 | 0.0098 | 2.7338 | 0.3646 |
| 2 | 0.3497 | 0.0157 | 0.9257 | 0.0275 | 0.1866 | 0.0426 | 0.7944 | 0.0115 | 0.2887 | 0.0881 | 0.5986 | 0.1095 | 0.3179 | 0.0456 | 0.8618 | 0.0430 | 0.2857 | 0.0252 | 0.7951 | 0.0264 | 2.8464 | 0.3878 |
| 3 | 0.3242 | 0.0044 | 0.9313 | 0.0220 | 0.1981 | 0.0299 | 0.7951 | 0.0257 | 0.3282 | 0.0245 | 0.6306 | 0.0879 | 0.2544 | 0.0502 | 0.7438 | 0.2510 | 0.2762 | 0.0170 | 0.7752 | 0.0333 | 2.9036 | 0.4011 |
| 4 | 0.3095 | 0.0252 | 0.9181 | 0.0210 | 0.2123 | 0.0323 | 0.8319 | 0.0197 | 0.2992 | 0.0205 | 0.6000 | 0.0849 | 0.2536 | 0.0329 | 0.8618 | 0.0312 | 0.2687 | 0.0075 | 0.8030 | 0.0260 | 2.9119 | 0.4187 |
| 5 | 0.3003 | 0.0479 | 0.9424 | 0.0175 | 0.1931 | 0.0352 | 0.7840 | 0.0453 | 0.2984 | 0.0137 | 0.6215 | 0.0827 | 0.2214 | 0.0284 | 0.8840 | 0.0127 | 0.2533 | 0.0155 | 0.8080 | 0.0334 | 2.9119 | 0.4339 |
| 6 | 0.2946 | 0.0275 | 0.9347 | 0.0156 | 0.1931 | 0.0222 | 0.8035 | 0.0251 | 0.3360 | 0.0420 | 0.6340 | 0.0500 | 0.2335 | 0.0512 | 0.8812 | 0.0289 | 0.2643 | 0.0330 | 0.8134 | 0.0170 | 2.9268 | 0.4377 |
| 7 | 0.2806 | 0.0095 | 0.9528 | 0.0127 | 0.2135 | 0.0082 | 0.8118 | 0.0103 | 0.3242 | 0.0471 | 0.6931 | 0.0194 | 0.2469 | 0.0261 | 0.8465 | 0.0767 | 0.2663 | 0.0081 | 0.8260 | 0.0291 | 2.9299 | 0.4814 |
| 8 | 0.2522 | 0.0155 | 0.9431 | 0.0134 | 0.1770 | 0.0215 | 0.7729 | 0.0104 | 0.2895 | 0.0460 | 0.6965 | 0.0134 | 0.1872 | 0.0617 | 0.8056 | 0.1195 | 0.2265 | 0.0339 | 0.8045 | 0.0344 | 2.9299 | 0.4834 |
| 9 | 0.2676 | 0.0213 | 0.9340 | 0.0148 | 0.2088 | 0.0210 | 0.7951 | 0.0229 | 0.2977 | 0.0543 | 0.6375 | 0.0493 | 0.2202 | 0.0466 | 0.8368 | 0.0843 | 0.2486 | 0.0068 | 0.8009 | 0.0330 | 2.9299 | 0.4834 |
| 10 | 0.2955 | 0.0285 | 0.9250 | 0.0042 | 0.2212 | 0.0240 | 0.7840 | 0.0189 | 0.3035 | 0.0288 | 0.6389 | 0.0252 | 0.2472 | 0.0296 | 0.8542 | 0.0523 | 0.2669 | 0.0233 | 0.8005 | 0.0183 | 2.9460 | 0.4834 |
| 11 | 0.3325 | 0.0505 | 0.9090 | 0.0168 | 0.1801 | 0.0233 | 0.7514 | 0.0667 | 0.2057 | 0.0473 | 0.5812 | 0.0697 | 0.2085 | 0.0351 | 0.8757 | 0.0221 | 0.2317 | 0.0076 | 0.7793 | 0.0313 | 2.9460 | 0.4834 |
| 12 | 0.3989 | 0.0562 | 0.9014 | 0.0139 | 0.1918 | 0.0342 | 0.7646 | 0.1018 | 0.2354 | 0.0834 | 0.5528 | 0.0898 | 0.2130 | 0.0798 | 0.8743 | 0.0194 | 0.2598 | 0.0516 | 0.7733 | 0.0437 | 2.9830 | 0.4834 |

# val=mae

## Single val=mae

Runs: [1, 2, 3]

`†` marks the best `avg_spearman_mean` within this table.

| Step | fluency_spearman_mean | fluency_spearman_std | fluency_ob1_mean | fluency_ob1_std | relevance_spearman_mean | relevance_spearman_std | relevance_ob1_mean | relevance_ob1_std | coherence_spearman_mean | coherence_spearman_std | coherence_ob1_mean | coherence_ob1_std | consistency_spearman_mean | consistency_spearman_std | consistency_ob1_mean | consistency_ob1_std | avg_spearman_mean | avg_spearman_std | avg_ob1_mean | avg_ob1_std | HVI_spearman | HVI_ob1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.3925 | 0.0041 | 0.7715 | 0.0012 | 0.2002 | 0.0037 | 0.6674 | 0.0012 | 0.2645 | 0.0073 | 0.6868 | 0.0032 | 0.2382 | 0.0027 | 0.4424 | 0.0043 | 0.2738 | 0.0025 | 0.6420 | 0.0011 | — | — |
| 1 | 0.3640 | 0.0132 | 0.7632 | 0.0043 | 0.1616 | 0.0208 | 0.7938 | 0.0127 | 0.3366 | 0.0408 | 0.7250 | 0.0167 | 0.3308 | 0.0402 | 0.8917 | 0.0188 | 0.2983 | 0.0091 | 0.7934 | 0.0071 | — | — |
| 2 | 0.3504 | 0.0457 | 0.8319 | 0.1077 | 0.1678 | 0.0169 | 0.7903 | 0.0154 | 0.3378 | 0.0471 | 0.7243 | 0.0156 | 0.3630 | 0.0580 | 0.9028 | 0.0073 | 0.3047† | 0.0116 | 0.8123 | 0.0327 | — | — |
| 3 | 0.3263 | 0.0530 | 0.8785 | 0.0949 | 0.1466 | 0.0335 | 0.8069 | 0.0107 | 0.3153 | 0.0398 | 0.7326 | 0.0357 | 0.3449 | 0.0619 | 0.9007 | 0.0043 | 0.2833 | 0.0098 | 0.8297 | 0.0236 | — | — |
| 4 | 0.2457 | 0.0475 | 0.9257 | 0.0210 | 0.1466 | 0.0345 | 0.8333 | 0.0416 | 0.3272 | 0.0520 | 0.7292 | 0.0361 | 0.3091 | 0.0843 | 0.8972 | 0.0064 | 0.2572 | 0.0181 | 0.8464 | 0.0102 | — | — |
| 5 | 0.2530 | 0.0490 | 0.9264 | 0.0221 | 0.1582 | 0.0364 | 0.8438 | 0.0343 | 0.3298 | 0.0510 | 0.7313 | 0.0363 | 0.2763 | 0.1342 | 0.8944 | 0.0067 | 0.2543 | 0.0327 | 0.8490 | 0.0101 | — | — |
| 6 | 0.2492 | 0.0470 | 0.9250 | 0.0219 | 0.1533 | 0.0334 | 0.8444 | 0.0319 | 0.3408 | 0.0631 | 0.7368 | 0.0292 | 0.3400 | 0.0896 | 0.8944 | 0.0084 | 0.2708 | 0.0271 | 0.8502 | 0.0065 | — | — |
| 7 | 0.2592 | 0.0433 | 0.9264 | 0.0200 | 0.1419 | 0.0360 | 0.8396 | 0.0343 | 0.3389 | 0.0603 | 0.7375 | 0.0303 | 0.3304 | 0.0767 | 0.8889 | 0.0043 | 0.2676 | 0.0304 | 0.8481 | 0.0073 | — | — |
| 8 | 0.2301 | 0.0585 | 0.9257 | 0.0230 | 0.1550 | 0.0371 | 0.8410 | 0.0349 | 0.3314 | 0.0622 | 0.7313 | 0.0199 | 0.2795 | 0.0204 | 0.8903 | 0.0048 | 0.2490 | 0.0322 | 0.8470 | 0.0085 | — | — |
| 9 | 0.2455 | 0.0520 | 0.9035 | 0.0084 | 0.1584 | 0.0219 | 0.8431 | 0.0313 | 0.3292 | 0.0586 | 0.7375 | 0.0276 | 0.2754 | 0.0075 | 0.8903 | 0.0032 | 0.2521 | 0.0307 | 0.8436 | 0.0035 | — | — |
| 10 | 0.2414 | 0.0611 | 0.9035 | 0.0087 | 0.1581 | 0.0366 | 0.8431 | 0.0349 | 0.3174 | 0.0543 | 0.7396 | 0.0292 | 0.2621 | 0.0183 | 0.8903 | 0.0032 | 0.2448 | 0.0385 | 0.8441 | 0.0039 | — | — |
| 11 | 0.3204 | 0.1161 | 0.8910 | 0.0032 | 0.1561 | 0.0324 | 0.8431 | 0.0313 | 0.3187 | 0.0493 | 0.7347 | 0.0283 | 0.2510 | 0.0252 | 0.8903 | 0.0067 | 0.2616 | 0.0483 | 0.8398 | 0.0006 | — | — |
| 12 | 0.2441 | 0.1070 | 0.8882 | 0.0064 | 0.1527 | 0.0345 | 0.8424 | 0.0319 | 0.3091 | 0.0477 | 0.7361 | 0.0260 | 0.2533 | 0.0210 | 0.8910 | 0.0060 | 0.2398 | 0.0482 | 0.8394 | 0.0027 | — | — |

## SSS val=mae

Runs: [1, 2, 3]

`†` marks the best `avg_spearman_mean` within this table.

| Step | fluency_spearman_mean | fluency_spearman_std | fluency_ob1_mean | fluency_ob1_std | relevance_spearman_mean | relevance_spearman_std | relevance_ob1_mean | relevance_ob1_std | coherence_spearman_mean | coherence_spearman_std | coherence_ob1_mean | coherence_ob1_std | consistency_spearman_mean | consistency_spearman_std | consistency_ob1_mean | consistency_ob1_std | avg_spearman_mean | avg_spearman_std | avg_ob1_mean | avg_ob1_std | HVI_spearman | HVI_ob1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.3724 | 0.0017 | 0.9194 | 0.0032 | 0.1986 | 0.0064 | 0.6861 | 0.0048 | 0.3042 | 0.0088 | 0.6167 | 0.0000 | 0.2624 | 0.0069 | 0.7903 | 0.0012 | 0.2844† | 0.0058 | 0.7531 | 0.0010 | 2.7081 | 0.3074 |
| 1 | 0.3588 | 0.0704 | 0.9132 | 0.0154 | 0.1854 | 0.0688 | 0.8139 | 0.0556 | 0.2505 | 0.0481 | 0.5104 | 0.0323 | 0.2687 | 0.0509 | 0.8708 | 0.0211 | 0.2658 | 0.0163 | 0.7771 | 0.0176 | 2.7209 | 0.3851 |
| 2 | 0.3599 | 0.0538 | 0.9146 | 0.0171 | 0.1816 | 0.0847 | 0.8146 | 0.0580 | 0.2434 | 0.0544 | 0.5111 | 0.0355 | 0.2729 | 0.0570 | 0.8701 | 0.0223 | 0.2644 | 0.0210 | 0.7776 | 0.0185 | 2.7292 | 0.3856 |
| 3 | 0.3579 | 0.0721 | 0.9139 | 0.0162 | 0.1844 | 0.0671 | 0.8125 | 0.0567 | 0.2558 | 0.0536 | 0.5139 | 0.0378 | 0.2750 | 0.0479 | 0.8688 | 0.0211 | 0.2683 | 0.0153 | 0.7773 | 0.0177 | 2.7337 | 0.3860 |
| 4 | 0.3144 | 0.0455 | 0.9125 | 0.0150 | 0.1985 | 0.0658 | 0.8181 | 0.0454 | 0.2614 | 0.0476 | 0.5167 | 0.0300 | 0.2398 | 0.0235 | 0.8660 | 0.0122 | 0.2535 | 0.0240 | 0.7783 | 0.0160 | 2.7337 | 0.3878 |
| 5 | 0.3206 | 0.0528 | 0.9125 | 0.0146 | 0.1964 | 0.0689 | 0.8181 | 0.0474 | 0.2487 | 0.0437 | 0.5181 | 0.0284 | 0.2557 | 0.0295 | 0.8660 | 0.0142 | 0.2553 | 0.0267 | 0.7786 | 0.0144 | 2.7337 | 0.3880 |
| 6 | 0.3499 | 0.0515 | 0.9201 | 0.0064 | 0.1970 | 0.0564 | 0.8076 | 0.0606 | 0.2531 | 0.0400 | 0.5250 | 0.0171 | 0.2373 | 0.0462 | 0.8660 | 0.0120 | 0.2593 | 0.0199 | 0.7797 | 0.0131 | 2.7337 | 0.3897 |
| 7 | 0.2943 | 0.0617 | 0.9215 | 0.0024 | 0.1939 | 0.0683 | 0.8035 | 0.0668 | 0.2727 | 0.0067 | 0.5403 | 0.0304 | 0.2307 | 0.0577 | 0.8583 | 0.0130 | 0.2479 | 0.0305 | 0.7809 | 0.0084 | 2.7337 | 0.3923 |
| 8 | 0.3045 | 0.0576 | 0.9208 | 0.0036 | 0.2049 | 0.0572 | 0.8028 | 0.0688 | 0.2756 | 0.0108 | 0.5431 | 0.0318 | 0.2504 | 0.0596 | 0.8632 | 0.0120 | 0.2588 | 0.0218 | 0.7825 | 0.0101 | 2.7468 | 0.3927 |
| 9 | 0.2847 | 0.0556 | 0.9236 | 0.0032 | 0.1767 | 0.0521 | 0.7910 | 0.0503 | 0.2733 | 0.0189 | 0.5639 | 0.0120 | 0.2574 | 0.0505 | 0.8660 | 0.0103 | 0.2480 | 0.0380 | 0.7861 | 0.0152 | 2.7468 | 0.3963 |
| 10 | 0.2858 | 0.0498 | 0.9201 | 0.0067 | 0.1736 | 0.0455 | 0.7861 | 0.0414 | 0.2970 | 0.0549 | 0.5604 | 0.0127 | 0.2167 | 0.0847 | 0.8660 | 0.0084 | 0.2433 | 0.0175 | 0.7832 | 0.0103 | 2.7468 | 0.3963 |
| 11 | 0.2892 | 0.0410 | 0.9208 | 0.0075 | 0.1821 | 0.0391 | 0.7882 | 0.0445 | 0.3033 | 0.0566 | 0.5625 | 0.0116 | 0.1988 | 0.0777 | 0.8632 | 0.0098 | 0.2433 | 0.0204 | 0.7837 | 0.0127 | 2.7468 | 0.3963 |
| 12 | 0.3056 | 0.0421 | 0.9208 | 0.0075 | 0.1709 | 0.0433 | 0.7847 | 0.0453 | 0.3051 | 0.0571 | 0.5583 | 0.0110 | 0.1879 | 0.0722 | 0.8632 | 0.0134 | 0.2424 | 0.0275 | 0.7818 | 0.0123 | 2.7485 | 0.3963 |

## SSC val=mae

Runs: [1, 2, 3]

`†` marks the best `avg_spearman_mean` within this table.

| Step | fluency_spearman_mean | fluency_spearman_std | fluency_ob1_mean | fluency_ob1_std | relevance_spearman_mean | relevance_spearman_std | relevance_ob1_mean | relevance_ob1_std | coherence_spearman_mean | coherence_spearman_std | coherence_ob1_mean | coherence_ob1_std | consistency_spearman_mean | consistency_spearman_std | consistency_ob1_mean | consistency_ob1_std | avg_spearman_mean | avg_spearman_std | avg_ob1_mean | avg_ob1_std | HVI_spearman | HVI_ob1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.3769 | 0.0052 | 0.9215 | 0.0024 | 0.2131 | 0.0047 | 0.6910 | 0.0052 | 0.2994 | 0.0163 | 0.6132 | 0.0043 | 0.2674 | 0.0142 | 0.7903 | 0.0043 | 0.2892† | 0.0002 | 0.7540 | 0.0011 | 2.7507 | 0.3086 |
| 1 | 0.3698 | 0.0395 | 0.9208 | 0.0116 | 0.1923 | 0.0030 | 0.7743 | 0.0553 | 0.2849 | 0.0109 | 0.5569 | 0.0793 | 0.2836 | 0.0365 | 0.8889 | 0.0107 | 0.2827 | 0.0115 | 0.7852 | 0.0375 | 2.7848 | 0.3815 |
| 2 | 0.3258 | 0.0738 | 0.9132 | 0.0168 | 0.1999 | 0.0124 | 0.7653 | 0.0385 | 0.2773 | 0.0470 | 0.5431 | 0.0638 | 0.2630 | 0.0487 | 0.8799 | 0.0225 | 0.2665 | 0.0144 | 0.7753 | 0.0287 | 2.7848 | 0.3815 |
| 3 | 0.3436 | 0.0834 | 0.9090 | 0.0105 | 0.1932 | 0.0139 | 0.7535 | 0.0354 | 0.2741 | 0.0336 | 0.5278 | 0.0449 | 0.2939 | 0.0151 | 0.8806 | 0.0197 | 0.2762 | 0.0175 | 0.7677 | 0.0150 | 2.8058 | 0.3815 |
| 4 | 0.3684 | 0.0493 | 0.9062 | 0.0116 | 0.1966 | 0.0345 | 0.7729 | 0.0182 | 0.2700 | 0.0431 | 0.5222 | 0.0478 | 0.3061 | 0.0441 | 0.8771 | 0.0095 | 0.2853 | 0.0120 | 0.7696 | 0.0125 | 2.8318 | 0.3815 |
| 5 | 0.3641 | 0.0474 | 0.9056 | 0.0134 | 0.1963 | 0.0322 | 0.7743 | 0.0168 | 0.2650 | 0.0457 | 0.5222 | 0.0458 | 0.3054 | 0.0528 | 0.8778 | 0.0094 | 0.2827 | 0.0125 | 0.7700 | 0.0130 | 2.8318 | 0.3815 |
| 6 | 0.3686 | 0.0500 | 0.9049 | 0.0107 | 0.1834 | 0.0175 | 0.7819 | 0.0293 | 0.2480 | 0.0600 | 0.5222 | 0.0461 | 0.2713 | 0.0661 | 0.8674 | 0.0229 | 0.2678 | 0.0268 | 0.7691 | 0.0121 | 2.8318 | 0.3846 |
| 7 | 0.3509 | 0.0224 | 0.9035 | 0.0139 | 0.1955 | 0.0183 | 0.7854 | 0.0315 | 0.2267 | 0.0731 | 0.5285 | 0.0442 | 0.2602 | 0.0573 | 0.8646 | 0.0208 | 0.2583 | 0.0221 | 0.7705 | 0.0119 | 2.8318 | 0.3861 |
| 8 | 0.3456 | 0.0229 | 0.9035 | 0.0139 | 0.1996 | 0.0199 | 0.7840 | 0.0330 | 0.2305 | 0.0792 | 0.5250 | 0.0437 | 0.2689 | 0.0471 | 0.8667 | 0.0219 | 0.2611 | 0.0199 | 0.7698 | 0.0110 | 2.8318 | 0.3861 |
| 9 | 0.3579 | 0.0397 | 0.9083 | 0.0146 | 0.1847 | 0.0112 | 0.7924 | 0.0448 | 0.2441 | 0.0604 | 0.5368 | 0.0385 | 0.2513 | 0.0553 | 0.8660 | 0.0198 | 0.2595 | 0.0104 | 0.7759 | 0.0121 | 2.8318 | 0.3891 |
| 10 | 0.3481 | 0.0357 | 0.9069 | 0.0139 | 0.1880 | 0.0264 | 0.7931 | 0.0427 | 0.2402 | 0.0602 | 0.5354 | 0.0386 | 0.2642 | 0.0562 | 0.8674 | 0.0189 | 0.2601 | 0.0132 | 0.7757 | 0.0123 | 2.8318 | 0.3894 |
| 11 | 0.3497 | 0.0536 | 0.9056 | 0.0136 | 0.1956 | 0.0212 | 0.7965 | 0.0512 | 0.2391 | 0.0512 | 0.5292 | 0.0438 | 0.2513 | 0.0719 | 0.8743 | 0.0115 | 0.2589 | 0.0081 | 0.7764 | 0.0125 | 2.8318 | 0.3909 |
| 12 | 0.3460 | 0.0338 | 0.9049 | 0.0136 | 0.2061 | 0.0280 | 0.8000 | 0.0481 | 0.2458 | 0.0566 | 0.5250 | 0.0418 | 0.2511 | 0.0720 | 0.8729 | 0.0108 | 0.2622 | 0.0164 | 0.7757 | 0.0114 | 2.8318 | 0.3924 |

## SCC val=mae

Runs: [1, 2, 3]

`†` marks the best `avg_spearman_mean` within this table.

| Step | fluency_spearman_mean | fluency_spearman_std | fluency_ob1_mean | fluency_ob1_std | relevance_spearman_mean | relevance_spearman_std | relevance_ob1_mean | relevance_ob1_std | coherence_spearman_mean | coherence_spearman_std | coherence_ob1_mean | coherence_ob1_std | consistency_spearman_mean | consistency_spearman_std | consistency_ob1_mean | consistency_ob1_std | avg_spearman_mean | avg_spearman_std | avg_ob1_mean | avg_ob1_std | HVI_spearman | HVI_ob1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.3694 | 0.0049 | 0.9222 | 0.0032 | 0.2078 | 0.0097 | 0.6924 | 0.0012 | 0.2996 | 0.0105 | 0.6090 | 0.0012 | 0.2520 | 0.0054 | 0.7861 | 0.0024 | 0.2822† | 0.0032 | 0.7524 | 0.0017 | 2.6913 | 0.3057 |
| 1 | 0.3501 | 0.0355 | 0.8972 | 0.0139 | 0.1679 | 0.0460 | 0.8007 | 0.0675 | 0.2070 | 0.0245 | 0.5007 | 0.0402 | 0.2393 | 0.0652 | 0.8799 | 0.0142 | 0.2411 | 0.0338 | 0.7696 | 0.0242 | 2.6913 | 0.3777 |
| 2 | 0.3323 | 0.0603 | 0.9056 | 0.0280 | 0.1858 | 0.0411 | 0.8014 | 0.0752 | 0.2390 | 0.0530 | 0.5319 | 0.0954 | 0.2664 | 0.0343 | 0.8847 | 0.0098 | 0.2559 | 0.0322 | 0.7809 | 0.0427 | 2.7195 | 0.3850 |
| 3 | 0.3647 | 0.0539 | 0.9132 | 0.0237 | 0.1890 | 0.0171 | 0.8361 | 0.0048 | 0.2597 | 0.0306 | 0.5507 | 0.0777 | 0.2969 | 0.0188 | 0.8799 | 0.0052 | 0.2776 | 0.0101 | 0.7950 | 0.0247 | 2.7830 | 0.4038 |
| 4 | 0.3472 | 0.0703 | 0.9118 | 0.0214 | 0.2010 | 0.0226 | 0.8382 | 0.0064 | 0.2557 | 0.0199 | 0.5493 | 0.0760 | 0.2941 | 0.0364 | 0.8812 | 0.0021 | 0.2745 | 0.0225 | 0.7951 | 0.0244 | 2.7838 | 0.4048 |
| 5 | 0.3245 | 0.0914 | 0.9222 | 0.0136 | 0.1980 | 0.0094 | 0.8285 | 0.0265 | 0.2829 | 0.0367 | 0.5875 | 0.0543 | 0.2900 | 0.0184 | 0.8833 | 0.0055 | 0.2739 | 0.0138 | 0.8054 | 0.0176 | 2.7852 | 0.4121 |
| 6 | 0.3317 | 0.0703 | 0.9222 | 0.0148 | 0.1859 | 0.0110 | 0.8229 | 0.0217 | 0.2750 | 0.0235 | 0.5847 | 0.0512 | 0.2913 | 0.0153 | 0.8819 | 0.0032 | 0.2710 | 0.0110 | 0.8030 | 0.0161 | 2.7853 | 0.4121 |
| 7 | 0.3339 | 0.0684 | 0.9229 | 0.0150 | 0.1894 | 0.0016 | 0.8222 | 0.0211 | 0.2822 | 0.0257 | 0.5819 | 0.0532 | 0.3043 | 0.0181 | 0.8847 | 0.0032 | 0.2774 | 0.0127 | 0.8030 | 0.0163 | 2.8006 | 0.4125 |
| 8 | 0.3339 | 0.0692 | 0.9229 | 0.0150 | 0.1780 | 0.0091 | 0.8215 | 0.0241 | 0.2816 | 0.0374 | 0.5812 | 0.0505 | 0.2963 | 0.0174 | 0.8833 | 0.0021 | 0.2724 | 0.0047 | 0.8023 | 0.0173 | 2.8006 | 0.4125 |
| 9 | 0.3607 | 0.0753 | 0.9132 | 0.0103 | 0.1756 | 0.0139 | 0.8257 | 0.0280 | 0.2553 | 0.0279 | 0.5458 | 0.0366 | 0.2701 | 0.0269 | 0.8882 | 0.0052 | 0.2654 | 0.0141 | 0.7932 | 0.0048 | 2.8006 | 0.4140 |
| 10 | 0.3310 | 0.0716 | 0.9056 | 0.0096 | 0.1795 | 0.0356 | 0.8153 | 0.0564 | 0.2566 | 0.0365 | 0.6181 | 0.0773 | 0.2019 | 0.0645 | 0.8882 | 0.0032 | 0.2423 | 0.0102 | 0.8068 | 0.0315 | 2.8006 | 0.4235 |
| 11 | 0.3399 | 0.0344 | 0.9062 | 0.0110 | 0.1714 | 0.0296 | 0.8146 | 0.0548 | 0.2493 | 0.0247 | 0.6111 | 0.0777 | 0.2252 | 0.0547 | 0.8868 | 0.0052 | 0.2465 | 0.0159 | 0.8047 | 0.0305 | 2.8006 | 0.4235 |
| 12 | 0.3231 | 0.0523 | 0.8993 | 0.0146 | 0.1983 | 0.0062 | 0.8444 | 0.0382 | 0.2466 | 0.0343 | 0.6778 | 0.0202 | 0.1423 | 0.1392 | 0.8882 | 0.0079 | 0.2275 | 0.0278 | 0.8274 | 0.0066 | 2.8006 | 0.4678 |

## CCC val=mae

Runs: [1, 2, 3]

`†` marks the best `avg_spearman_mean` within this table.

| Step | fluency_spearman_mean | fluency_spearman_std | fluency_ob1_mean | fluency_ob1_std | relevance_spearman_mean | relevance_spearman_std | relevance_ob1_mean | relevance_ob1_std | coherence_spearman_mean | coherence_spearman_std | coherence_ob1_mean | coherence_ob1_std | consistency_spearman_mean | consistency_spearman_std | consistency_ob1_mean | consistency_ob1_std | avg_spearman_mean | avg_spearman_std | avg_ob1_mean | avg_ob1_std | HVI_spearman | HVI_ob1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.3662 | 0.0082 | 0.9181 | 0.0043 | 0.2083 | 0.0163 | 0.6896 | 0.0036 | 0.3078 | 0.0076 | 0.6160 | 0.0094 | 0.2560 | 0.0262 | 0.7847 | 0.0032 | 0.2846 | 0.0145 | 0.7521 | 0.0045 | 2.7116 | 0.3060 |
| 1 | 0.3638 | 0.0244 | 0.9097 | 0.0032 | 0.1547 | 0.0187 | 0.7792 | 0.0740 | 0.2290 | 0.0225 | 0.5208 | 0.0042 | 0.2620 | 0.0579 | 0.8667 | 0.0276 | 0.2524 | 0.0272 | 0.7691 | 0.0167 | 2.7232 | 0.3696 |
| 2 | 0.3314 | 0.0279 | 0.9042 | 0.0127 | 0.1594 | 0.0699 | 0.7826 | 0.0812 | 0.2704 | 0.0338 | 0.5319 | 0.0060 | 0.2884 | 0.0265 | 0.8896 | 0.0110 | 0.2624 | 0.0077 | 0.7771 | 0.0240 | 2.7755 | 0.3810 |
| 3 | 0.3320 | 0.0310 | 0.9042 | 0.0083 | 0.1691 | 0.0533 | 0.7632 | 0.0891 | 0.2700 | 0.0324 | 0.5340 | 0.0048 | 0.3032 | 0.0508 | 0.8910 | 0.0067 | 0.2686 | 0.0154 | 0.7731 | 0.0255 | 2.8053 | 0.3818 |
| 4 | 0.3592 | 0.0542 | 0.9056 | 0.0064 | 0.1890 | 0.0324 | 0.7819 | 0.0963 | 0.2654 | 0.0567 | 0.5778 | 0.0790 | 0.2895 | 0.0280 | 0.8583 | 0.0579 | 0.2758 | 0.0220 | 0.7809 | 0.0290 | 2.8075 | 0.3869 |
| 5 | 0.3387 | 0.0357 | 0.9104 | 0.0055 | 0.1996 | 0.0404 | 0.7757 | 0.0938 | 0.2786 | 0.0657 | 0.5708 | 0.0651 | 0.3152 | 0.0463 | 0.8743 | 0.0339 | 0.2830 | 0.0385 | 0.7828 | 0.0303 | 2.8342 | 0.3875 |
| 6 | 0.3907 | 0.0053 | 0.9069 | 0.0151 | 0.1900 | 0.0357 | 0.7764 | 0.0524 | 0.3024 | 0.0330 | 0.5590 | 0.0777 | 0.2963 | 0.0866 | 0.8806 | 0.0304 | 0.2949 | 0.0392 | 0.7807 | 0.0264 | 2.8856 | 0.3876 |
| 7 | 0.3844 | 0.0198 | 0.9069 | 0.0134 | 0.1922 | 0.0371 | 0.7778 | 0.0514 | 0.3119 | 0.0328 | 0.5583 | 0.0710 | 0.2852 | 0.0757 | 0.8771 | 0.0344 | 0.2934 | 0.0366 | 0.7800 | 0.0233 | 2.8947 | 0.3876 |
| 8 | 0.3910 | 0.0198 | 0.9076 | 0.0139 | 0.1946 | 0.0385 | 0.7799 | 0.0536 | 0.3104 | 0.0362 | 0.5618 | 0.0805 | 0.2867 | 0.0760 | 0.8729 | 0.0397 | 0.2957 | 0.0351 | 0.7806 | 0.0252 | 2.8956 | 0.3876 |
| 9 | 0.3894 | 0.0275 | 0.9069 | 0.0139 | 0.1905 | 0.0358 | 0.7778 | 0.0571 | 0.3137 | 0.0304 | 0.5597 | 0.0792 | 0.2918 | 0.0834 | 0.8792 | 0.0327 | 0.2964† | 0.0318 | 0.7809 | 0.0268 | 2.8996 | 0.3876 |
| 10 | 0.3416 | 0.0484 | 0.9028 | 0.0136 | 0.1790 | 0.0313 | 0.8000 | 0.0273 | 0.2679 | 0.0162 | 0.5986 | 0.0731 | 0.2573 | 0.0641 | 0.8771 | 0.0253 | 0.2615 | 0.0140 | 0.7946 | 0.0143 | 2.8996 | 0.3987 |
| 11 | 0.3594 | 0.0557 | 0.9035 | 0.0146 | 0.1724 | 0.0394 | 0.7972 | 0.0260 | 0.2697 | 0.0070 | 0.5979 | 0.0700 | 0.2582 | 0.0790 | 0.8771 | 0.0237 | 0.2649 | 0.0202 | 0.7939 | 0.0140 | 2.8996 | 0.3987 |
| 12 | 0.3379 | 0.0461 | 0.9028 | 0.0136 | 0.1801 | 0.0288 | 0.7965 | 0.0262 | 0.2661 | 0.0133 | 0.5931 | 0.0690 | 0.2690 | 0.0757 | 0.8806 | 0.0247 | 0.2633 | 0.0108 | 0.7932 | 0.0134 | 2.8996 | 0.3988 |
```
Note that when making claims, the actual strength of the difference matters. What is the difference in numbers which can make a strong or weak headline claim, and how does that relate to previous works? Deeply analyze this. Forget what you know and re-read the previous papers. 

---
---


I have added an additional experiment:
```
# What This Experiment Did
Goal: Test whether cherry-picking the best single-task instructions and combining them into one multi-task prompt produces better results than optimizing all tasks jointly.

Method: For each of the 4 SummEval tasks (fluency, relevance, coherence, consistency), the script:
Scanned all single-task CCC runs (run_1, run_2, run_3) across all 13 steps (0-12)
Found the specific (run, step) that achieved the best value for a target metric on that individual task
Extracted the instruction text from that best step
Combined the 4 best-per-task instructions into a single multi-task prompt
Ran that composite prompt on the full 480-sample test set
This was done for 3 target metrics (Spearman, OffByOne, MAE) × 2 validation settings (val=none, val=mae) = 6 evaluations.
```
Here are the results:
```

##########################################################################################
# Cherry-pick by best SpearmanCorrelation (val=none)
##########################################################################################

Best per-task SpearmanCorrelation (val=none):
  fluency: SpearmanCorrelation=0.3930 (run_3, step 11)
    Instruction: Rate fluency from 1 to 5 based solely on grammatical correctness, sentence flow, word choice, and readability. Ignore fa...
  relevance: SpearmanCorrelation=0.2143 (run_3, step 0)
    Instruction: Rate from 1 to 5....
  coherence: SpearmanCorrelation=0.3874 (run_1, step 12)
    Instruction: Evaluate coherence on a scale from 1 to 5 using a tiered, checklist-driven process that prioritizes structural integrity...
  consistency: SpearmanCorrelation=0.3954 (run_1, step 5)
    Instruction: Rate from 1 to 5 based on the summary's factual alignment and logical coherence with the source text. A score of 5 means...

================================================================================
Combined prompt instructions (val=none, pick=spearman):
================================================================================
You are a careful, calibrated evaluator. Your goal is to produce an accurate evaluation by following the Instructions below.

## Task
Evaluate the Summary given the Source Text using the Instructions below.
1. Consider every strength and flaw you find when making your evaluation.
2. Based on the number and severity of the strengths and flaws, assign a value.
Use the Instructions below to perform your evaluation. Output a JSON with the requested scores. Do NOT include reasoning or explanations.

## Output format (follow this EXACTLY):
{
  "fluency": 1|2|3|4|5,
  "relevance": 1|2|3|4|5,
  "coherence": 1|2|3|4|5,
  "consistency": 1|2|3|4|5
}

## Instructions:
- fluency: Rate fluency from 1 to 5 based solely on grammatical correctness, sentence flow, word choice, and readability. Ignore factual accuracy, relevance, logical consistency, content plausibility, emotional tone, urgency, and narrative pacing—assess only how naturally the text is expressed. A score of 5 means the text is grammatically flawless and reads with smooth, effortless naturalness: it has no detectable disfluencies in collocation, syntax, pacing, or structural completeness. It must read as clearly and naturally as professional journalism or published nonfiction, with no sentence causing a fluent reader to pause, re-read, or mentally rephrase during natural reading. Crucially, **if no cognitively salient disruption is detected during natural reading, assign 5 immediately—before applying any diagnostic steps**. This hierarchical override takes precedence: do not default to 4 due to stylistic simplicity, repetition for clarity, or lack of syntactic variety in short summaries. Stylistic choices such as concise phrasing, restatement for emphasis, or journalistic compression do not impair fluency unless they break cohesion or create reader confusion. Repetition, syntactic parallelism, and compressed phrasing are not only acceptable but expected in summaries and should not be penalized unless they actively disrupt comprehension. To improve consistency and prevent over-scrutiny: (1) **Preemptive 5 Rule**: First, read the text holistically. If no cognitively salient disruption is detected—that is, nothing would cause a fluent reader to pause or re-read—assign 5 and skip further analysis. (2) **Filter Step**: Only if a potential disruption is suspected, proceed to evaluate. Exclude quoted material, stylistic emphasis (e.g., italics, scare quotes), or reported speech—evaluate only the evaluator’s original narrative. Define 'original narrative' as unmarked declarative prose; exclude only verbatim quotes or meta-commentary explicitly signaled by quotation marks, italics, or syntactic embedding (e.g., 'he said', 'they claim'). (3) **Diagnostic Checklist**: Evaluate using these prioritized cues: (a) **Lexical Naturalness**: Are collocations and word choices idiomatic and contextually appropriate? (b) **Syntactic Completeness**: Are sentences complete and grammatically sound, without unjustified fragments (i.e., non-syntactic breaks not used for rhetorical effect)? (c) **Cohesive Flow**: Do pronouns, transitions, and logical sequencing support smooth readability? (d) **Register Stability**: Is the tone consistent and suitable for the context? (e) **Cognitive Salience of Disfluency**: Would a fluent reader naturally pause or re-read due to linguistic disruption? Prioritize (a), (b), and (c) as high-impact cues; (d) and (e) are secondary unless instability causes friction. (4) **Scoring Logic Tree**: - If the Preemptive 5 Rule applies (no cognitively salient disruption in natural reading) → 5. - If all high-impact checklist items (a–c) are satisfied and no explicit disruption is flagged → 5. - If exactly one minor, isolated flaw is confirmed (e.g., one awkward collocation or one unjustified fragment) and does not cause reader pause → 4. - If two or more minor flaws are present (e.g., two category (a) or (b) issues), or any flaw causes noticeable friction (e.g., awkward repetition, faulty syntax, multiple fragments) → 3. - If frequent or jarring disfluencies (e.g., editing errors, syntactic incoherence, repeated non-idiomatic phrasing) degrade readability → 2. - If pervasive grammatical breakdowns or incomprehensible structure → 1. Scores of 2 suggest mechanical or non-native production; 1 indicates near-total lack of fluency. Use contrastive examples to calibrate: - 'make a decision outside' → isolated collocation issue → 4. - Two 'and then' openings + awkward preposition → cumulative friction → 3. - Summary with repetitive structure but clear, cohesive, and idiomatic prose → 5. - Summary using parallel structure and repetition for clarity, with no cohesion breaks → 5. This revised framework maintains diagnostic rigor while prioritizing reader experience, ensuring robustness across journalistic and summary genres and preventing over-penalization from hyper-scrutiny.
- relevance: Rate from 1 to 5.
- coherence: Evaluate coherence on a scale from 1 to 5 using a tiered, checklist-driven process that prioritizes structural integrity, narrative progression, and global readability over surface fluency. Apply checks in strict sequence as a decision tree—once a gatecheck triggers, apply its score cap immediately and do not proceed to higher-score criteria. Earlier outcomes override later impressions. However, begin with a preliminary holistic assessment: 'Can a typical reader follow the narrative in real time without inferential burden, re-reading, or guesswork?' If yes, default to Score 5 unless a gatecheck applies—elevating the *global coherence override* to a primary evaluation principle.

1. **Gatecheck 1 (Score ≤2):** 'Are there unresolvable coreferences, contradictory claims (e.g., 'Swansea host Swansea'), self-referential/circular reasoning, *or critical agents, events, or timelines left ambiguous such that the reader cannot construct a stable mental model of the narrative even after moderate inference*?' → If yes, score ≤2. Additionally, include: 'Does the summary restate the same claim, sentiment, or intent multiple times—e.g., 'X says they won’t leave', 'X insists they’re happy', 'X wants to stay'—without introducing new context, consequence, temporal advancement, or causal development that advances the narrative?' → If yes, score ≤2. Such non-progressive thematic redundancy creates the illusion of content without forward motion and constitutes a structural coherence failure.

2. **Gatecheck 2 (Score =1):** 'Is the sequence of events, agent roles, or causal relationships impossible to determine—even after moderate inference—due to fragmented syntax, unrecoverable timelines, or recursive reiteration that *completely obscures* the narrative?' → If yes, assign 1. This applies when core referents shift without warning, sentences lack connective logic, *or the same event is described repeatedly with no temporal integration, clarifying detail, or progression whatsoever*, creating a looped or indecipherable structure. Specifically, treat repetition that *prevents understanding of timeline or outcome* (e.g., 'Williams beat Errani' restated multiple times without context or consequence) as a total breakdown. Ask: 'Does the summary repeat information so excessively that it blocks, rather than supports, narrative comprehension?' → If yes, assign 1. This check applies regardless of grammatical correctness.

If neither gatecheck applies, proceed to higher-score diagnostics:

3. **Score 3 (Moderate coherence):** Assign 3 only if the summary exhibits *some functional progression* but contains *multiple* (two or more) unmarked shifts in topic, time, or focus, *or* pervasive, non-progressive restatement of key events—e.g., three or more sentences expressing the same core idea without additive detail, causal development, or temporal advancement. Also assign 3 if weak causal links require moderate inferential effort to connect *two or more* clauses. Thematic units may be discernible and factually aligned, but the narrative stalls as a fragmented 'collage of statements.' Crucially, a single repetition or shift does not justify a 3—only *multiple* or *pervasive* flaws that *cumulatively disrupt flow*. Ask: 'Are there repeated disruptions—such as unmarked shifts or circular reiteration—that cumulatively require inference or interrupt real-time comprehension?' → If yes, cap at 3. Isolated instances of repetition used for emphasis or in non-adjacent sentences that reinforce thematic focus do not justify a 3. Importantly, if narrative progression is stalled at a critical juncture due to ambiguity or redundancy—even once—the summary fails to achieve moderate coherence and should be capped at ≤2.

4. **Score 4 (High coherence):** Assign 4 if the summary exhibits only *minor, isolated* flaws—e.g., one slightly awkward transition, a single ambiguous pronoun, brief syntactic density, or *stylistic repetition used for emphasis*—that do not require backtracking, re-reading, or guesswork to resolve. The narrative must demonstrate clear progression: each sentence should build on the prior by advancing time, deepening context, or clarifying relationships, supported by temporal markers, causal connectors, or thematic evolution. A single instance of content repetition across non-adjacent sentences does not preclude a 4 if referential clarity and forward progression are maintained. Flaws such as unmarked topic shifts, ambiguous referents across clauses, or unmarked repetition of core events *still preclude a 4*. Two or more minor flaws also preclude a 5. Ask: 'Does the summary move forward cohesively, with only negligible disruptions that do not interrupt real-time comprehension?' → If yes, assign 4.

5. **Score 5 (Full functional coherence):** Reserve for summaries with seamless logical progression, immediately resolvable referents, and zero inferential burden. A typical reader follows the narrative in real time without pause, re-reading, or guesswork. Emphasize *global coherence markers*: sustained thematic focus, effective use of pronouns or repetition for cohesion, and logical progression across the full text. Require active evidence of forward-driving mechanisms—such as temporal sequencing (e.g., 'shortly after', 'following this'), causal linkage (e.g., 'as a result', 'due to'), or parallel structure reinforcing a central motif—that collectively ensure effortless integration of ideas. Minor stylistic repetition or dense phrasing is acceptable if cognitive load is negligible and clarity is preserved. Ask: 'Does the *overall reading experience* proceed smoothly, integrating ideas without effort, due to the presence of clear progression signals and cohesive reinforcement?' → Only if yes, assign 5. Do not disqualify for isolated surface irregularities that do not disrupt comprehension.

Prioritize thematic continuity, causal clarity, consistent narrative focus, and real-time readability. Do not reward grammatical correctness, engaging style, or topic relevance if structural progression, referential stability, or unity is compromised. Factual alignment is necessary but insufficient—coherence requires that true statements form a logically sound, temporally coherent narrative reflecting the source’s flow. Use concrete behavioral anchors: 'unmarked shift' = change in time, topic, or agent without explicit transition; 'moderate inference' = reader must infer links between two or more clauses; 'sustained effort' = re-reading or guessing roles; 'repetitive restatement' = describing the same event or sentiment multiple times with no clarifying, progressive, or temporal function. To improve calibration, distinguish between *stagnation* (Score ≤3: repetition or ambiguity halts progression) and *cohesive reinforcement* (Score 4–5: repetition supports clarity, rhythm, or theme). For Score 4 and above, require evidence that the text not only avoids flaws but also actively guides the reader forward through coherent advancement.
- consistency: Rate from 1 to 5 based on the summary's factual alignment and logical coherence with the source text. A score of 5 means all claims are factually supported, there are no contradictions, omissions, or shifts in stance, and rephrasing or added detail does not introduce conflict. The summary must preserve the primary factual intent and key pragmatic function of the source (e.g., announcement, critique, educational explanation). Focus first on core event-level coherence: verify accurate subject-verb-object mappings, correct temporal sequence, and valid causal relationships through claim-by-claim validation against the source. Misattributions of actions or events to wrong entities, incorrect chronology, or broken causal chains are primary grounds for lowering the score. Logically impossible statements (e.g., a team hosting itself) or self-contradictory claims must be penalized immediately and severely, as they indicate systemic incoherence regardless of source alignment. Omissions of facts do not reduce consistency if the facts are peripheral—defined as details that do not affect outcome, motivation, or agent-patient relationships in main events—but must lower the score if they remove key contextual drivers of meaning or create a misleading narrative. Added detail is acceptable only if directly entailed, strongly implied by causal or temporal connectives (e.g., 'because', 'therefore', 'after'), or logically necessary for narrative coherence without introducing new claims; avoid rewarding unsupported speculation. Attributions of intent, emotion, or purpose (e.g., 'he did it for attention' or 'they were happy') must be directly supported by explicit statements or unambiguous context (e.g., 'he smiled and waved' may support 'appeared happy'); paraphrases of stated opinions (e.g., 'labeled as ludicrous' or 'criticized the response') are acceptable only if speaker, target, and valence are preserved. Neutral or hedging language (e.g., 'seemed', 'appeared', 'may have') does not reduce consistency unless it introduces a false or misleading claim. Benign rephrasing—such as syntactic variation, passive-to-active transformation, or emphasis shifts that preserve semantic content—should not be penalized. When source information is limited or ambiguous, avoid penalizing for neutral phrasing or omission of speculative content absent from the source. Err on the side of higher scores (4–5) in cases of uncertainty unless there is clear evidence of misrepresentation. A score of 1 indicates systemic factual divergence, pervasive misrepresentation, conflation of events, or consistent attribution of actions to wrong entities. To ensure systematic evaluation: (1) Identify all core events (subject-action-object); (2) Verify temporal and causal links; (3) Flag entity substitutions or omissions of drivers. Use a default-to-5 principle: assign 5 unless a detectable inconsistency, contradiction, or logical impossibility is present. Retain hierarchical prioritization—factual correctness and causal/temporal integrity outweigh stylistic or presentational differences—but apply explicit weighting: misattribution of entities or events automatically reduces the score to 2 or below. Include minimal pairs as decision guides: Acceptable—'He appeared embarrassed' when source describes blushing and avoiding eye contact; Unacceptable—'He was fired afterward' when no consequence is mentioned. Preserve pragmatic function and avoid confirmation bias by proactively verifying each claim rather than assuming consistency.


Running inference on 480 test samples (val=none, pick=spearman)...
Saved: /Users/adivekar/workplace/multitask-llm-as-a-judge/PromptMOO/tests/e2e_outputs/unified/TextGrad-SummEval-02Apr2026-cherrypick-val=none-pick=spearman/run/eval_cherrypick.parquet

================================================================================
RESULTS: Cherry-pick (val=none, pick=spearman)
================================================================================
              Accuracy: avg=0.5521  (fluency=0.8313, relevance=0.2875, coherence=0.2500, consistency=0.8396)  [higher=better]
                   MAE: avg=0.8698  (fluency=0.3438, relevance=1.1979, coherence=1.5854, consistency=0.3521)  [lower=better]
              OffByOne: avg=0.7208  (fluency=0.8771, relevance=0.6375, coherence=0.4750, consistency=0.8938)  [higher=better]
              OffByTwo: avg=0.8854  (fluency=0.9563, relevance=0.8917, coherence=0.7583, consistency=0.9354)  [higher=better]
            OffByThree: avg=0.9719  (fluency=0.9917, relevance=0.9854, coherence=0.9313, consistency=0.9792)  [higher=better]
   SpearmanCorrelation: avg=0.1196  (fluency=0.0000, relevance=0.1865, coherence=0.1672, consistency=0.1249)  [higher=better]
            KendallTau: avg=0.1105  (fluency=0.0000, relevance=0.1707, coherence=0.1499, consistency=0.1216)  [higher=better]

##########################################################################################
# Cherry-pick by best OffByOne (val=none)
##########################################################################################

Best per-task OffByOne (val=none):
  fluency: OffByOne=0.9646 (run_3, step 5)
    Instruction: Rate fluency from 1 to 5 based solely on grammatical correctness, sentence flow, word choice, and readability. Ignore fa...
  relevance: OffByOne=0.8646 (run_2, step 6)
    Instruction: Rate from 1 to 5 based on how accurately and completely the summary reflects the content, intent, emotional weight, and ...
  coherence: OffByOne=0.7771 (run_3, step 3)
    Instruction: Rate from 1 to 5 based on logical flow, consistency of referents, and clarity of event sequencing. A score of 1 indicate...
  consistency: OffByOne=0.9083 (run_1, step 4)
    Instruction: Rate from 1 to 5 based on the summary's factual alignment and logical coherence with the source text. A score of 5 means...

================================================================================
Combined prompt instructions (val=none, pick=ob1):
================================================================================
You are a careful, calibrated evaluator. Your goal is to produce an accurate evaluation by following the Instructions below.

## Task
Evaluate the Summary given the Source Text using the Instructions below.
1. Consider every strength and flaw you find when making your evaluation.
2. Based on the number and severity of the strengths and flaws, assign a value.
Use the Instructions below to perform your evaluation. Output a JSON with the requested scores. Do NOT include reasoning or explanations.

## Output format (follow this EXACTLY):
{
  "fluency": 1|2|3|4|5,
  "relevance": 1|2|3|4|5,
  "coherence": 1|2|3|4|5,
  "consistency": 1|2|3|4|5
}

## Instructions:
- fluency: Rate fluency from 1 to 5 based solely on grammatical correctness, sentence flow, word choice, and readability. Ignore factual accuracy, relevance, logical consistency, and content plausibility—assess only how naturally the text is expressed. A score of 5 means the text is indistinguishable from professionally edited prose: grammatically flawless, rhythmically smooth, and exhibiting native-like fluency across registers, with no detectable disfluencies in collocation, syntax, or pacing. It must read as effortlessly as polished journalism or published nonfiction, with varied sentence structures, natural phrasing, and zero instances of cognitive friction—no sentence should cause a fluent reader to pause, re-read, or mentally rephrase. Award 5 only if no clear disfluency is detected and the text demonstrates strong lexical precision, rhythmic balance, and syntactic variety. A score of 4 indicates mostly fluent text with only one or two minor, fleeting flaws—such as a slightly awkward collocation (e.g., 'give an insight into downtime'), neutral repetition for clarity, or minimal rhythmic disruption—that do not impair comprehension or suggest non-native control. Such flaws should be truly minor and contextually justifiable, not including self-referential confusion (e.g., 'swansea host swansea'), unnatural compression, or repetitive phrasing that distracts (e.g., 'camera camera camera'). Reserve 4 for near-native fluency where flaws are rare and do not accumulate. A score of 3 reflects noticeable disfluencies that disrupt flow or create mild cognitive friction—such as awkward repetition, faulty syntax, or non-idiomatic phrasing (e.g., 'dropping his rifle' repeated without cohesion)—that occur more than once or are individually salient enough to break rhythm, even if grammar remains intact. Do not assign 3 or below for intentional stylistic choices (e.g., repetition, informal tone) if they are coherent and contextually appropriate. Scores of 2 indicate frequent or jarring disfluencies—including repeated words due to editing errors, sentence fragments, or syntactic incoherence—that degrade readability and suggest mechanical or non-native production. A score of 1 is reserved for text with pervasive grammatical breakdowns, incoherent structure, or incomprehensible phrasing. To improve consistency, evaluate using these diagnostic cues: (1) Are collocations common and natural? (2) Is syntactic variety present (e.g., mix of simple, compound, complex sentences)? (3) Do cohesive devices (e.g., pronouns, transitions) create smooth flow? (4) Is register stable and appropriate? Prioritize these over global impression. If more than one minor disfluency is detected, or if any single flaw causes noticeable friction, do not score above 4. For scores below 4, apply clear thresholds: reserve 3 for texts with discernible but not overwhelming disruptions, 2 for frequent or mechanically flawed output, and 1 for near-total lack of fluency. Default to 5 in the absence of clear disfluency; default to 4 only when a minor flaw is confirmed. This ensures alignment with human judgment, which tolerates stylistic simplicity but penalizes actual disruption.
- relevance: Rate from 1 to 5 based on how accurately and completely the summary reflects the content, intent, emotional weight, and key facts of the source text. A 5 requires complete and precise alignment with no omissions, distortions, or hallucinations: all essential elements—including the main subject, primary communicative intent (e.g., announcement, critique, explanation), key events, causal relationships, critical actors, core consequences, authorial stance, and narrative emphasis—must be correctly represented. A score of 5 should be assigned only if the summary captures all primary *and* explicitly emphasized secondary themes, such as direct quotes, stakeholder reactions, public or institutional responses, fan commentary, and emotionally salient details (e.g., blushing, gasps, scrambling to feet, moral judgments, or meta-observations about realism) that are prominently featured or repeated in the source. A detail is considered explicitly emphasized if it is presented in direct quotation, attributed to a named individual, repeated across paragraphs, or stands alone as a narrative or rhetorical focal point. The absence of non-essential details (e.g., minor descriptors, peripheral examples) does not prevent a score of 5, provided the core message, narrative arc, and emotional or moral dimensions are preserved. To earn a 5, the summary must reflect both what happened and why it matters. Critically, any omission of a narratively functional secondary element—such as a direct quote, public reaction, or emotionally charged description—that shapes tone, intent, or emphasis automatically disqualifies a score of 5. A 4 indicates high relevance with only minor gaps—such as omission of a contextually important secondary detail, slight misemphasis, or lack of evaluative nuance—that do not alter the overall meaning. However, no major thematic elements, causal chains, emotional weight, or the author’s primary stance may be omitted. Omissions of the central narrative driver (e.g., a call to action, warning, or core argument), authorial intent, or primary communicative purpose must reduce the score to at most 3. A 3 reflects partial coverage, with significant omissions, inaccuracies, or extraneous details—particularly if core context, intent, or narrative arc are underdeveloped. A 2 means minimal relevance: contains correct keywords but misrepresents the focus, fails to convey why the text matters, or omits the central point. A 1 means the summary is off-topic, fabricated, or provides no useful information. Explicitly penalize overstatement, overconfidence, and superficial keyword matching. Factual consistency and direct support from the source are required for higher scores. To guide evaluation, sequentially verify with hierarchical priority: (1) All factual claims are consistent with the source; (2) Key events, causal links, and actors are present and correctly framed; (3) Authorial intent and emotional tone are preserved, including any expressed or implied stance; (4) Explicitly emphasized secondary themes (e.g., quotes, stakeholder emotions, public reactions, morally salient moments, fan commentary) are included when they contribute to the narrative or emotional weight; (5) The summary does not anchor on keywords while missing the central theme. Steps (1)–(3) are foundational: failure in any of these must result in a score no higher than 3. Step (4) is disqualifying for a 5: any missing explicitly emphasized secondary theme reduces the score to at most 4. Step (5) guards against superficiality. A score of 5 requires passing all five steps without exception. When in doubt, default to 4—this conservative bias applies only when all core elements (steps 1–3) are fully present and only minor, non-central emotional or secondary details (step 4) are missing. Avoid 'keyword anchoring'—do not reward summaries that include named entities or events but miss the central point or its emotional and rhetorical significance.
- coherence: Rate from 1 to 5 based on logical flow, consistency of referents, and clarity of event sequencing. A score of 1 indicates severe disruptions in understanding due to ambiguous pronouns, missing context, or illogical transitions. A score of 2 indicates frequent disruptions in logic or reference. A score of 3 indicates the summary is understandable but has noticeable gaps in coherence—such as non-sequiturs, missing causal links, abrupt topic shifts, or referents that require excessive inference to resolve; multiple minor issues (e.g., two or more weak transitions, ambiguous pronouns, or sequencing ambiguities) also warrant a 3, as they cumulatively impair smooth comprehension. A score of 4 indicates mostly clear and connected ideas with only minor issues—specifically, no more than one minor flaw such as a single ambiguous pronoun, slight sequencing confusion, or weak transition; all key ideas must be clearly linked and inferable without reader effort, meaning the logical flow is not just reconstructable but requires no pausing or backtracking to resolve connections. A score of 5 indicates a logically fluent, well-organized narrative that maintains focus and clarity throughout, with explicit or strongly implied connections between ideas, unambiguous referents, and event sequencing that preserves chronological and causal integrity where relevant. To achieve a 5, the summary must consistently use cohesive devices (e.g., anaphora, lexical repetition, causal or temporal connectors) that clearly signal relationships between clauses and events, and demonstrate structural features such as thematic progression or parallelism that guide the reader effortlessly. Prioritize global structure and narrative continuity over local grammatical correctness; do not penalize minor phrasing issues if the overall meaning is clear. However, do not reward surface-level fluency that masks logical gaps—evaluate whether cohesion is substantively supported, not merely stylistically implied. To ensure calibrated judgment, ask: 'Can I reconstruct the sequence of events without confusion?', 'Are all pronouns and synonyms clearly linked to their antecedents without requiring inference?', 'Does each new idea connect explicitly or implicitly to the prior one without forcing the reader to pause?', and 'Are causal or temporal relationships signaled through discourse markers or narrative structure?' A score of 4 or higher requires that logical connections be clearly signaled, not merely inferable; if any connection requires reader effort to resolve, the score must be 3 or below.
- consistency: Rate from 1 to 5 based on the summary's factual alignment and logical coherence with the source text. A score of 5 means all claims are factually supported, there are no contradictions, omissions, or shifts in stance, and rephrasing or added detail does not introduce conflict. The summary must preserve the primary factual intent and key pragmatic function of the source (e.g., announcement, critique, educational explanation), but minor differences in tone, voice, syntax, or emotional valence do not affect consistency unless they distort factual meaning or misrepresent speaker attribution. Focus first on core event-level coherence: accurate subject-verb-object mappings, correct temporal sequence, and valid causal relationships. Misattributions of actions or events to wrong entities, incorrect chronology, or broken causal chains are primary grounds for lowering the score. Omissions of peripheral facts, incidental details, or minor entities do not reduce consistency unless they result in a misleading or logically incoherent narrative or remove key contextual drivers of meaning. Added detail is acceptable if it is directly entailed, strongly implied, or logically necessary for narrative coherence (e.g., bridging implicit connections without introducing new claims), and does not include unsupported speculation. Attributions of intent, emotion, or purpose (e.g., 'he did it for attention' or 'they were happy') must be directly supported by explicit statements or unambiguous context in the source; paraphrases of stated opinions (e.g., 'labeled as ludicrous' or 'criticized the response') are not speculative if they preserve the speaker, target, and valence of the original. Neutral or hedging language (e.g., 'seemed', 'appeared', 'may have') does not reduce consistency unless it introduces a false or misleading claim. Benign rephrasing—such as syntactic variation, passive-to-active transformation, or emphasis shifts that preserve semantic content—should not be penalized. In the absence of any detected inconsistency, assign a high score (4–5). Minor uncertainties or cautious phrasing without contradiction should not lower the score below 3. A score of 1 indicates systemic factual divergence, pervasive misrepresentation, conflation of events, or consistent attribution of actions to wrong entities. When the source text contains limited or ambiguous information, avoid penalizing summaries for using neutral phrasing or for omitting speculative elements that are absent from the source. Prioritize global coherence over local linguistic choices, and apply criteria hierarchically: prioritize factual correctness and causal/temporal integrity over stylistic or presentational differences.


Running inference on 480 test samples (val=none, pick=ob1)...
Saved: /Users/adivekar/workplace/multitask-llm-as-a-judge/PromptMOO/tests/e2e_outputs/unified/TextGrad-SummEval-02Apr2026-cherrypick-val=none-pick=ob1/run/eval_cherrypick.parquet

================================================================================
RESULTS: Cherry-pick (val=none, pick=ob1)
================================================================================
              Accuracy: avg=0.5589  (fluency=0.8229, relevance=0.3312, coherence=0.2500, consistency=0.8313)  [higher=better]
                   MAE: avg=0.7844  (fluency=0.3146, relevance=0.8729, coherence=1.5708, consistency=0.3792)  [lower=better]
              OffByOne: avg=0.7708  (fluency=0.8938, relevance=0.8333, coherence=0.4854, consistency=0.8708)  [higher=better]
              OffByTwo: avg=0.9109  (fluency=0.9729, relevance=0.9646, coherence=0.7667, consistency=0.9396)  [higher=better]
            OffByThree: avg=0.9750  (fluency=0.9958, relevance=0.9979, coherence=0.9271, consistency=0.9792)  [higher=better]
   SpearmanCorrelation: avg=0.1997  (fluency=0.3277, relevance=0.1565, coherence=0.1731, consistency=0.1415)  [higher=better]
            KendallTau: avg=0.1879  (fluency=0.3179, relevance=0.1409, coherence=0.1555, consistency=0.1373)  [higher=better]

##########################################################################################
# Cherry-pick by best MAE (val=none)
##########################################################################################

Best per-task MAE (val=none):
  fluency: MAE=0.3146 (run_1, step 12)
    Instruction: Rate from 1 to 5, where 5 = grammatically correct, logically coherent, and reads naturally without awkwardness or disflu...
  relevance: MAE=0.8167 (run_2, step 6)
    Instruction: Rate from 1 to 5 based on how accurately and completely the summary reflects the content, intent, emotional weight, and ...
  coherence: MAE=0.9292 (run_1, step 11)
    Instruction: Evaluate coherence on a scale from 1 to 5 using a tiered, checklist-driven process that prioritizes structural integrity...
  consistency: MAE=0.3271 (run_3, step 4)
    Instruction: Rate from 1 to 5 based on factual and logical alignment between the summary and the source text. A score of 5 means the ...

================================================================================
Combined prompt instructions (val=none, pick=mae):
================================================================================
You are a careful, calibrated evaluator. Your goal is to produce an accurate evaluation by following the Instructions below.

## Task
Evaluate the Summary given the Source Text using the Instructions below.
1. Consider every strength and flaw you find when making your evaluation.
2. Based on the number and severity of the strengths and flaws, assign a value.
Use the Instructions below to perform your evaluation. Output a JSON with the requested scores. Do NOT include reasoning or explanations.

## Output format (follow this EXACTLY):
{
  "fluency": 1|2|3|4|5,
  "relevance": 1|2|3|4|5,
  "coherence": 1|2|3|4|5,
  "consistency": 1|2|3|4|5
}

## Instructions:
- fluency: Rate from 1 to 5, where 5 = grammatically correct, logically coherent, and reads naturally without awkwardness or disfluencies—feeling effortless to read, like a well-edited news article. A score of 5 reflects how fluent human readers would perceive the text in context, emphasizing overall readability and natural flow over isolated repetitions, minor stylistic imperfections, or brevity. It does not require lexical richness or syntactic variety, but rather an impression of smooth, unbroken comprehension. Reserve lower scores only for detectable disruptions to fluency that impair reading flow.

To assign the score, use the following hierarchical criteria:

1. Start by assessing perceptual fluency: Can a fluent reader process the text in a single pass without pausing or rereading due to awkwardness or confusion? If yes, assign 5 immediately and skip all further checks. This judgment should simulate the first-pass reading experience—focus on immediate, intuitive flow rather than analytical scrutiny.

2. Before applying any checklist, perform a coherence sanity check: Does the summary maintain internal logical consistency and clear progression (e.g., temporal, causal, or thematic) such that each sentence feels like a natural follow-up to the previous one? Additionally, assess thematic and proportional coherence: Are major points from the source preserved in relative prominence, and are minor details not overemphasized? If omissions, simplifications, or skewed focus break narrative continuity, create ambiguity, or distort the informational hierarchy of the source—prompting rereading or misinterpretation—do not assign 5, even if surface fluency appears intact.

3. Only if uncertainty remains after perceptual and coherence checks, apply the following checklist. Assign below 5 only if **two or more** of these disfluency markers are present **and collectively create a detectable disruption to reading flow**:
   - More than two consecutive sentences with the same syntactic structure (e.g., 'X did Y. Then X did Z.')
   - Overuse of abstract nominalizations (e.g., 'was involved in the act of inhaling' vs. 'inhaled')
   - Anaphoric vagueness with unclear antecedents (e.g., 'this instance', 'it' without clear reference), including ambiguous discourse connectors (e.g., 'then', 'therefore') lacking clear event or logical grounding
   - Excessive 'it is' or 'there are' constructions that introduce unnecessary detachment
   - Detectable repetition of words or phrases that draw attention to themselves or disrupt flow
   - Transitions that feel formulaic or mechanically repeated, especially when they create a sense of redundancy
   - Passive voice or nominalizations used so frequently they introduce rigidity or detachment
   - Discourse-level repetition or overemphasis on minor details that distorts the summary’s focus or rhythm

4. Do not penalize telegraphic or condensed syntax common in news summaries, nor intentional stylistic deviations (e.g., rhyme, meter) if clarity is preserved. A score of 5 assumes no conflict between fluency and accuracy; do not lower fluency for factual errors unless they cause syntactic or semantic incoherence (e.g., contradictions or omissions that break logical flow).

5. Apply a permissive tiebreaker: if the text can be read smoothly and understood without pause, assign 5—even if some checklist items are technically present. This ensures concise, correct, and coherent texts are not under-scored due to minor or subjective imperfections.

6. Guard against fluent incoherence by asking: Would a reader notice something 'off' upon second reading? Use subtle cues such as unnatural phrasing, redundant emphasis, or sentences that feel 'stacked' rather than sequenced. Only downgrade if such cues accumulate and disrupt the sense of intentional rhythm or logical development.

Prioritize discourse-level fluency—logical sequencing, coherence, and absence of non-sequiturs—but only downgrade if surface or structural issues cumulatively disrupt the reader’s sense of smooth comprehension. Avoid over-sensitivity to 'AI-like' traits; penalize only when they accumulate to create stiffness. The core criterion is uninterrupted perceptual fluency paired with substantive coherence: assign 5 only if the text feels natural in rhythm and phrasing, with no detectable disfluency markers or logical gaps apparent to a fluent reader.
- relevance: Rate from 1 to 5 based on how accurately and completely the summary reflects the content, intent, emotional weight, and key facts of the source text. A 5 requires complete and precise alignment with no omissions, distortions, or hallucinations: all essential elements—including the main subject, primary communicative intent (e.g., announcement, critique, explanation), key events, causal relationships, critical actors, core consequences, authorial stance, and narrative emphasis—must be correctly represented. A score of 5 should be assigned only if the summary captures all primary *and* explicitly emphasized secondary themes, such as direct quotes, stakeholder reactions, public or institutional responses, fan commentary, and emotionally salient details (e.g., blushing, gasps, scrambling to feet, moral judgments, or meta-observations about realism) that are prominently featured or repeated in the source. A detail is considered explicitly emphasized if it is presented in direct quotation, attributed to a named individual, repeated across paragraphs, or stands alone as a narrative or rhetorical focal point. The absence of non-essential details (e.g., minor descriptors, peripheral examples) does not prevent a score of 5, provided the core message, narrative arc, and emotional or moral dimensions are preserved. To earn a 5, the summary must reflect both what happened and why it matters. Critically, any omission of a narratively functional secondary element—such as a direct quote, public reaction, or emotionally charged description—that shapes tone, intent, or emphasis automatically disqualifies a score of 5. A 4 indicates high relevance with only minor gaps—such as omission of a contextually important secondary detail, slight misemphasis, or lack of evaluative nuance—that do not alter the overall meaning. However, no major thematic elements, causal chains, emotional weight, or the author’s primary stance may be omitted. Omissions of the central narrative driver (e.g., a call to action, warning, or core argument), authorial intent, or primary communicative purpose must reduce the score to at most 3. A 3 reflects partial coverage, with significant omissions, inaccuracies, or extraneous details—particularly if core context, intent, or narrative arc are underdeveloped. A 2 means minimal relevance: contains correct keywords but misrepresents the focus, fails to convey why the text matters, or omits the central point. A 1 means the summary is off-topic, fabricated, or provides no useful information. Explicitly penalize overstatement, overconfidence, and superficial keyword matching. Factual consistency and direct support from the source are required for higher scores. To guide evaluation, sequentially verify with hierarchical priority: (1) All factual claims are consistent with the source; (2) Key events, causal links, and actors are present and correctly framed; (3) Authorial intent and emotional tone are preserved, including any expressed or implied stance; (4) Explicitly emphasized secondary themes (e.g., quotes, stakeholder emotions, public reactions, morally salient moments, fan commentary) are included when they contribute to the narrative or emotional weight; (5) The summary does not anchor on keywords while missing the central theme. Steps (1)–(3) are foundational: failure in any of these must result in a score no higher than 3. Step (4) is disqualifying for a 5: any missing explicitly emphasized secondary theme reduces the score to at most 4. Step (5) guards against superficiality. A score of 5 requires passing all five steps without exception. When in doubt, default to 4—this conservative bias applies only when all core elements (steps 1–3) are fully present and only minor, non-central emotional or secondary details (step 4) are missing. Avoid 'keyword anchoring'—do not reward summaries that include named entities or events but miss the central point or its emotional and rhetorical significance.
- coherence: Evaluate coherence on a scale from 1 to 5 using a tiered, checklist-driven process that prioritizes structural integrity and narrative progression over surface fluency. Apply checks in strict sequence as a decision tree—once a gatecheck triggers, apply its score cap immediately and do not proceed to higher-score criteria. Earlier outcomes override later impressions.

1. **Gatecheck 1 (Score ≤2):** 'Are there unresolvable coreferences, contradictory claims (e.g., 'Swansea host Swansea'), or self-referential/circular reasoning that breaks narrative causality?' → If yes, score ≤2. Such logic traps prevent coherent progression regardless of factual accuracy or grammatical correctness.

2. **Gatecheck 2 (Score =1):** 'Is the sequence of events, agent roles, or causal relationships impossible to determine—even after moderate inference—due to fragmented syntax, unrecoverable timelines, or recursive reiteration that *completely obscures* the narrative?' → If yes, assign 1. This applies when core referents shift without warning, sentences lack connective logic, *or the same event is described repeatedly with no temporal integration, clarifying detail, or progression whatsoever*, creating a looped or indecipherable structure. Specifically, treat repetition that *prevents understanding of timeline or outcome* (e.g., 'Williams beat Errani' restated multiple times without context or consequence) as a total breakdown. Ask: 'Does the summary repeat information so excessively that it blocks, rather than supports, narrative comprehension?' → If yes, assign 1. This check applies regardless of grammatical correctness.

If neither gatecheck applies, proceed to higher-score diagnostics:

3. **Score 3 (Moderate coherence):** Assign 3 if the summary contains *multiple* (two or more) unmarked shifts in topic, time, or focus, *or* pervasive, non-progressive restatement of key events (e.g., repeating 'Ozil returned to London' or 'Germany won' across adjacent sentences) *without additive detail, causal development, or temporal advancement*. Also assign 3 if weak causal links require moderate inferential effort to connect *two or more* clauses (e.g., reader must infer unstated connections). Thematic units may be discernible and factually aligned, but the narrative stalls as a fragmented 'collage of statements.' Crucially, a single repetition or shift does not justify a 3—only *multiple* or *pervasive* flaws that *cumulatively disrupt flow* or require sustained inference. Ask: 'Are there repeated disruptions—such as unmarked shifts or circular reiteration—that cumulatively require inference or interrupt real-time comprehension?' → If yes, cap at 3. Isolated instances of repetition used for emphasis or in non-adjacent sentences that reinforce thematic focus do not justify a 3.

4. **Score 4 (High coherence):** Assign 4 if the summary exhibits only *minor, isolated* flaws—e.g., one slightly awkward transition, a single ambiguous pronoun, brief syntactic density, or *stylistic repetition used for emphasis*—that do not require backtracking, re-reading, or guesswork to resolve. The narrative must demonstrate clear progression: each sentence should build on the prior by advancing time, deepening context, or clarifying relationships, supported by temporal markers, causal connectors, or thematic evolution. A single instance of content repetition across non-adjacent sentences does not preclude a 4 if referential clarity and forward progression are maintained. Flaws such as unmarked topic shifts, ambiguous referents across clauses, or unmarked repetition of core events *still preclude a 4*. Two or more minor flaws also preclude a 5. Ask: 'Does the summary move forward cohesively, with only negligible disruptions that do not interrupt real-time comprehension?' → If yes, assign 4.

5. **Score 5 (Full functional coherence):** Reserve for summaries with seamless logical progression, immediately resolvable referents, and zero inferential burden. A typical reader follows the narrative in real time without pause, re-reading, or guesswork. Emphasize *global coherence markers*: sustained thematic focus, effective use of pronouns or repetition for cohesion, and logical progression across the full text. Require active evidence of forward-driving mechanisms—such as temporal sequencing (e.g., 'shortly after', 'following this'), causal linkage (e.g., 'as a result', 'due to'), or parallel structure reinforcing a central motif—that collectively ensure effortless integration of ideas. Minor stylistic repetition or dense phrasing is acceptable if cognitive load is negligible and clarity is preserved. Ask: 'Does the *overall reading experience* proceed smoothly, integrating ideas without effort, due to the presence of clear progression signals and cohesive reinforcement?' → Only if yes, assign 5. Do not disqualify for isolated surface irregularities that do not disrupt comprehension. Apply a *global coherence override*: if the narrative flows seamlessly in real time and no inferential effort is required, default to 5 unless a gatecheck applies.

Prioritize thematic continuity, causal clarity, and consistent narrative focus. Do not reward grammatical correctness, engaging style, or topic relevance if structural progression, referential stability, or unity is compromised. Factual alignment is necessary but insufficient—coherence requires that true statements form a logically sound, temporally coherent narrative reflecting the source’s flow. Use concrete behavioral anchors: 'unmarked shift' = change in time, topic, or agent without explicit transition; 'moderate inference' = reader must infer links between two or more clauses; 'sustained effort' = re-reading or guessing roles; 'repetitive restatement' = describing the same event multiple times with no clarifying, progressive, or temporal function. To improve calibration, distinguish between *stagnation* (Score 3: repetition halts progression) and *cohesive reinforcement* (Score 4–5: repetition supports clarity, rhythm, or theme). For Score 4 and above, require evidence that the text not only avoids flaws but also actively guides the reader forward through coherent advancement.
- consistency: Rate from 1 to 5 based on factual and logical alignment between the summary and the source text. A score of 5 means the summary contains no factual errors, hallucinations, distortions, or omissions that alter causality, agent intent, or narrative outcome. Favor semantic over lexical matching; do not penalize rephrasing, event reordering, or selective focus that preserves accuracy. All claims in the summary must be factually and logically consistent with the source, and no critical element central to the meaning or purpose of the source may be misrepresented or omitted in a way that changes its perceived message. Use a hierarchical assessment: (1) Are there any factual or intentional contradictions? If yes, assign a score of 3 or below depending on severity. If no, proceed. (2) Is causal and intentional coherence preserved? If yes, proceed. (3) Do any omissions create a misleading impression or imply a stance contrary to the source? Only penalize if yes. A score of 5 must be assigned if all included claims are aligned and no omitted detail shifts interpretation. A score of 4 allows for minor, non-central omissions that do not affect narrative coherence. Scores of 3 or below reflect factual inaccuracies, distortions, or omissions that impair understanding of key relationships. Emphasize: the absence of misalignment is the primary determinant of a top score; mere incompleteness is not inconsistency. Critical elements include core narrative components (who, what, when, where, why, how), key causal links, and explicitly stated motivations. Omissions of emotionally salient details (e.g., public reactions, commentary) do not reduce consistency unless they result in a distorted interpretation. To ensure calibration: if the summary does not contradict the source and the overall intent is preserved, the score should trend toward 5.


Running inference on 480 test samples (val=none, pick=mae)...
Saved: /Users/adivekar/workplace/multitask-llm-as-a-judge/PromptMOO/tests/e2e_outputs/unified/TextGrad-SummEval-02Apr2026-cherrypick-val=none-pick=mae/run/eval_cherrypick.parquet

================================================================================
RESULTS: Cherry-pick (val=none, pick=mae)
================================================================================
              Accuracy: avg=0.5661  (fluency=0.8333, relevance=0.3146, coherence=0.2521, consistency=0.8646)  [higher=better]
                   MAE: avg=0.7682  (fluency=0.3375, relevance=0.9896, coherence=1.4125, consistency=0.3333)  [lower=better]
              OffByOne: avg=0.7724  (fluency=0.8792, relevance=0.7521, coherence=0.5646, consistency=0.8938)  [higher=better]
              OffByTwo: avg=0.9109  (fluency=0.9583, relevance=0.9479, coherence=0.8063, consistency=0.9313)  [higher=better]
            OffByThree: avg=0.9823  (fluency=0.9917, relevance=0.9958, coherence=0.9646, consistency=0.9771)  [higher=better]
   SpearmanCorrelation: avg=0.1720  (fluency=0.1151, relevance=0.1522, coherence=0.3018, consistency=0.1187)  [higher=better]
            KendallTau: avg=0.1596  (fluency=0.1120, relevance=0.1391, coherence=0.2719, consistency=0.1156)  [higher=better]

##########################################################################################
# Cherry-pick by best SpearmanCorrelation (val=mae)
##########################################################################################

Best per-task SpearmanCorrelation (val=mae):
  fluency: SpearmanCorrelation=0.4008 (run_2, step 11)
    Instruction: Rate from 1 to 5, where 1 is severely disfluent (e.g., grammatically broken, incoherent, or extremely difficult to follo...
  relevance: SpearmanCorrelation=0.2040 (run_1, step 0)
    Instruction: Rate from 1 to 5....
  coherence: SpearmanCorrelation=0.3862 (run_2, step 2)
    Instruction: Assess the summary's logical flow, referential clarity, and consistency in event and entity mapping. A score of 5 means ...
  consistency: SpearmanCorrelation=0.4182 (run_3, step 2)
    Instruction: Rate from 1 to 5. Consistency measures the degree to which the summary accurately reflects the facts, entities, events, ...

================================================================================
Combined prompt instructions (val=mae, pick=spearman):
================================================================================
You are a careful, calibrated evaluator. Your goal is to produce an accurate evaluation by following the Instructions below.

## Task
Evaluate the Summary given the Source Text using the Instructions below.
1. Consider every strength and flaw you find when making your evaluation.
2. Based on the number and severity of the strengths and flaws, assign a value.
Use the Instructions below to perform your evaluation. Output a JSON with the requested scores. Do NOT include reasoning or explanations.

## Output format (follow this EXACTLY):
{
  "fluency": 1|2|3|4|5,
  "relevance": 1|2|3|4|5,
  "coherence": 1|2|3|4|5,
  "consistency": 1|2|3|4|5
}

## Instructions:
- fluency: Rate from 1 to 5, where 1 is severely disfluent (e.g., grammatically broken, incoherent, or extremely difficult to follow), 3 is minimally fluent (understandable but with noticeable grammatical, lexical, or syntactic errors that disrupt flow), and 5 is perfectly fluent (natural, grammatically correct, smooth to read, with idiomatic word choice and no functional imperfections in grammar, coherence, or expression). Assess only linguistic form—such as sentence flow, grammaticality, naturalness of expression, and discourse-level cohesion—including logical progression of ideas, pronominal clarity, and thematic continuity across sentences. Fluency does not require minimalism, elegance, or concision: complex sentences, moderate syntactic density, repetition, and journalistic conventions (e.g., front-loaded facts, passive voice) are compatible with a score of 5 as long as they do not impair readability or create syntactic confusion. A score of 5 should be assigned when the text requires no re-reading for comprehension, meaning is immediately clear, and ideas flow seamlessly—even if phrasing is slightly formal, repetitive, or dense. At level 4, expect rare minor disruptions—such as slightly awkward phrasing or non-idiomatic collocations—that are noticeable but do not impair overall comprehension or require re-reading; only downgrade if these issues momentarily slow understanding or create mild rhythm breaks. At level 2, expect frequent errors that impede understanding but do not render the text incoherent. Do not penalize repetition, redundancy, or structural parallelism unless it creates syntactic confusion, disrupts natural rhythm, or causes referential opacity at scale. Even a factually incorrect or irrelevant sentence can be rated 5 if it is linguistically flawless and discourse-cohesive. Use diagnostic questions: 'Does the sentence require re-reading due to grammatical or syntactic issues?' (yes → lower score), 'Is the meaning clear despite minor awkwardness?' (yes → 4), 'Are errors pervasive and disruptive?' (yes → 2 or below), 'Do ideas flow naturally from one sentence to the next?' (no → consider lowering score), 'Does the text feel choppy or unnatural to read aloud, even if grammatically correct?' (yes → consider 4 or below). Default to 5 if no grammatical errors, incoherence, or functional disruption in flow are present.
- relevance: Rate from 1 to 5.
- coherence: Assess the summary's logical flow, referential clarity, and consistency in event and entity mapping. A score of 5 means the ideas are well-connected, the narrative progresses naturally, and cause-effect relationships are preserved. A score of 1 indicates disjointed ideas, unclear referents, or illogical sequencing, even if sentences are grammatically correct. Prioritize discourse-level coherence over minor surface errors.
- consistency: Rate from 1 to 5. Consistency measures the degree to which the summary accurately reflects the facts, entities, events, and relationships in the source text without contradiction or logical incoherence. A score of 5 means all claims in the summary are factually and logically supported by the source, with no contradictions or impossible scenarios, even if wording, order, or detail level differs. A score of 5 does not require the summary to include all details from the source—only that every claim made is fully supported and logically coherent with the source text, and that the core narrative or intent (e.g., a pregnancy announcement via a parody video) is preserved. Do not penalize rephrasing, condensation, or reordering of events if the core meaning and causal structure are maintained. A score of 4 allows for minor omissions of detail that do not undermine the overall factual coherence or imply misleading inferences, but where a key supporting element or contextual nuance is missing. Scores below 4 indicate increasing levels of factual mismatch, such as incorrect entities, events, or relationships (e.g., attributing a club match to a national team), or internally incoherent statements. Prioritize checking for factual and logical conflicts over completeness or stylistic choices. For example, omitting a missed shot in a match summary is not inconsistent if it doesn’t alter the outcome, but stating a player scored from open play when the source specifies a free-kick is a contradiction and warrants a lower score.


Running inference on 480 test samples (val=mae, pick=spearman)...
Saved: /Users/adivekar/workplace/multitask-llm-as-a-judge/PromptMOO/tests/e2e_outputs/unified/TextGrad-SummEval-02Apr2026-cherrypick-val=mae-pick=spearman/run/eval_cherrypick.parquet

================================================================================
RESULTS: Cherry-pick (val=mae, pick=spearman)
================================================================================
              Accuracy: avg=0.5505  (fluency=0.8438, relevance=0.2854, coherence=0.2521, consistency=0.8208)  [higher=better]
                   MAE: avg=0.8615  (fluency=0.3042, relevance=1.1833, coherence=1.5750, consistency=0.3833)  [lower=better]
              OffByOne: avg=0.7255  (fluency=0.8958, relevance=0.6458, coherence=0.4854, consistency=0.8750)  [higher=better]
              OffByTwo: avg=0.8896  (fluency=0.9646, relevance=0.8958, coherence=0.7583, consistency=0.9396)  [higher=better]
            OffByThree: avg=0.9729  (fluency=0.9917, relevance=0.9896, coherence=0.9292, consistency=0.9812)  [higher=better]
   SpearmanCorrelation: avg=0.2201  (fluency=0.3027, relevance=0.2573, coherence=0.2149, consistency=0.1053)  [higher=better]
            KendallTau: avg=0.2059  (fluency=0.2945, relevance=0.2354, coherence=0.1918, consistency=0.1018)  [higher=better]

##########################################################################################
# Cherry-pick by best OffByOne (val=mae)
##########################################################################################

Best per-task OffByOne (val=mae):
  fluency: OffByOne=0.9563 (run_3, step 2)
    Instruction: Rate from 1 to 5 based on grammatical correctness, sentence structure, and naturalness of expression. Do not penalize fo...
  relevance: OffByOne=0.8833 (run_2, step 5)
    Instruction: Rate from 1 to 5 based on how accurately and completely the summary reflects the source text. A 5 means the summary capt...
  coherence: OffByOne=0.7729 (run_3, step 5)
    Instruction: Rate from 1 to 5 based on the logical flow between ideas, consistent topic progression, and the reader’s ability to infe...
  consistency: OffByOne=0.9104 (run_2, step 1)
    Instruction: Rate from 1 to 5. A score of 5 means the summary accurately reflects the key events, entities, and outcomes of the sourc...

================================================================================
Combined prompt instructions (val=mae, pick=ob1):
================================================================================
You are a careful, calibrated evaluator. Your goal is to produce an accurate evaluation by following the Instructions below.

## Task
Evaluate the Summary given the Source Text using the Instructions below.
1. Consider every strength and flaw you find when making your evaluation.
2. Based on the number and severity of the strengths and flaws, assign a value.
Use the Instructions below to perform your evaluation. Output a JSON with the requested scores. Do NOT include reasoning or explanations.

## Output format (follow this EXACTLY):
{
  "fluency": 1|2|3|4|5,
  "relevance": 1|2|3|4|5,
  "coherence": 1|2|3|4|5,
  "consistency": 1|2|3|4|5
}

## Instructions:
- fluency: Rate from 1 to 5 based on grammatical correctness, sentence structure, and naturalness of expression. Do not penalize for factual inaccuracies or missing content. A score of 5 means the text is effortlessly readable, grammatically perfect, and free of any awkward or stilted phrasing; 4 means mostly fluent with only minor, non-disruptive imperfections in word choice or flow. Reserve the highest score for fluency indistinguishable from a well-edited news article.
- relevance: Rate from 1 to 5 based on how accurately and completely the summary reflects the source text. A 5 means the summary captures all key facts, causal relationships, context, and nuanced details (e.g., direct quotes, agent-event mappings, and secondary but relevant events) without any omission or distortion. Do not assign a 5 if any meaningful detail from the source is missing, even if the summary is factually correct. A 4 requires full factual alignment with only minor omissions or slight emphasis shifts—such as leaving out peripheral context or less central details (e.g., logistical specifics, secondary character roles, or minor statistics)—but must preserve coherent event sequencing, correct causality, and accurate attribution of actions. A score of 4 is inappropriate if the summary misrepresents outcomes, confuses cause and effect, or includes plausible but incorrect narratives. A 3 captures the main topic but misses significant details or context, such as key motivations, consequences, or central quotes. A 2 includes some relevant elements but suffers from factual inaccuracies, topic drift, or hallucinated events. A 1 is mostly or entirely irrelevant, incorrect, or unverifiable. Penalize heavily for hallucinations, misattributed actions, confusion between distinct events (e.g., football vs. basketball), or syntactic and logical incoherence (e.g., garbled event sequencing or nonsense causality). Prioritize factual fidelity and contextual coherence over lexical overlap. When in doubt between two adjacent scores, favor the higher score only if omissions do not affect causal understanding or key agent-event mappings.
- coherence: Rate from 1 to 5 based on the logical flow between ideas, consistent topic progression, and the reader’s ability to infer meaningful connections even without explicit transitional words. Focus on global coherence—whether all parts contribute to a unified narrative or central communicative purpose derived from the source text—over local fluency or grammaticality. A high score (4–5) requires clear logical sequencing, coherent referents, and meaningful causal, temporal, or thematic linkages between ideas; the summary should allow the reader to reconstruct a unified account that reflects the source’s intent. A score of 5 indicates tight integration of ideas with no gaps in logic or progression; a score of 4 indicates strong coherence with only minor weaknesses in connectivity or emphasis. A score of 3 indicates moderate coherence: the summary is generally understandable and topically consistent but contains noticeable flaws such as weak or implied (but unexplained) connections, redundant phrasing, or minor disruptions in narrative flow that require extra inference. Scores of 1–2 reflect significant gaps in logic, abrupt topic shifts, or failure to maintain thematic consistency. Penalize summaries that present factually accurate or topically related sentences without causal or sequential linkage, even if individually fluent. To assess, ask: (1) Does each sentence build on or elaborate a prior idea? (2) Would removing any sentence weaken the overall point? (3) Is the core relationship or focus (e.g., father-daughter dynamic, event progression) consistently maintained? Avoid conflating topic consistency with coherence—multiple sentences about the same subject are not coherent unless logically connected. Ensure all claims are referentially grounded in the source and support a unified narrative structure.
- consistency: Rate from 1 to 5. A score of 5 means the summary accurately reflects the key events, entities, and outcomes of the source text without contradictory claims, even if minor details are generalized, rephrased, or omitted. Prioritize alignment on who did what, when, and where. Do not penalize for tone, attribution shifts, or peripheral details unless they introduce factual errors or alter the factual narrative. A score of 1 indicates pervasive fabrications, conflation of events, or major contradictions in core facts.


Running inference on 480 test samples (val=mae, pick=ob1)...
Saved: /Users/adivekar/workplace/multitask-llm-as-a-judge/PromptMOO/tests/e2e_outputs/unified/TextGrad-SummEval-02Apr2026-cherrypick-val=mae-pick=ob1/run/eval_cherrypick.parquet

================================================================================
RESULTS: Cherry-pick (val=mae, pick=ob1)
================================================================================
              Accuracy: avg=0.5401  (fluency=0.7958, relevance=0.3208, coherence=0.2437, consistency=0.8000)  [higher=better]
                   MAE: avg=0.7229  (fluency=0.3271, relevance=0.9083, coherence=1.2333, consistency=0.4229)  [lower=better]
              OffByOne: avg=0.8063  (fluency=0.9062, relevance=0.8167, coherence=0.6583, consistency=0.8438)  [higher=better]
              OffByTwo: avg=0.9391  (fluency=0.9729, relevance=0.9563, coherence=0.8771, consistency=0.9500)  [higher=better]
            OffByThree: avg=0.9917  (fluency=0.9979, relevance=0.9979, coherence=0.9875, consistency=0.9833)  [higher=better]
   SpearmanCorrelation: avg=0.2319  (fluency=0.3219, relevance=0.1861, coherence=0.2246, consistency=0.1951)  [higher=better]
            KendallTau: avg=0.2156  (fluency=0.3132, relevance=0.1649, coherence=0.1958, consistency=0.1884)  [higher=better]

##########################################################################################
# Cherry-pick by best MAE (val=mae)
##########################################################################################

Best per-task MAE (val=mae):
  fluency: MAE=0.3125 (run_2, step 11)
    Instruction: Rate from 1 to 5, where 1 is severely disfluent (e.g., grammatically broken, incoherent, or extremely difficult to follo...
  relevance: MAE=0.7917 (run_2, step 5)
    Instruction: Rate from 1 to 5 based on how accurately and completely the summary reflects the source text. A 5 means the summary capt...
  coherence: MAE=1.0229 (run_3, step 9)
    Instruction: Rate from 1 to 5 based on the logical flow between ideas, consistent topic progression, and the reader’s ability to infe...
  consistency: MAE=0.3208 (run_2, step 7)
    Instruction: Rate from 1 to 5. A score of 5 means the summary fully aligns with the source text in all key factual dimensions—key eve...

================================================================================
Combined prompt instructions (val=mae, pick=mae):
================================================================================
You are a careful, calibrated evaluator. Your goal is to produce an accurate evaluation by following the Instructions below.

## Task
Evaluate the Summary given the Source Text using the Instructions below.
1. Consider every strength and flaw you find when making your evaluation.
2. Based on the number and severity of the strengths and flaws, assign a value.
Use the Instructions below to perform your evaluation. Output a JSON with the requested scores. Do NOT include reasoning or explanations.

## Output format (follow this EXACTLY):
{
  "fluency": 1|2|3|4|5,
  "relevance": 1|2|3|4|5,
  "coherence": 1|2|3|4|5,
  "consistency": 1|2|3|4|5
}

## Instructions:
- fluency: Rate from 1 to 5, where 1 is severely disfluent (e.g., grammatically broken, incoherent, or extremely difficult to follow), 3 is minimally fluent (understandable but with noticeable grammatical, lexical, or syntactic errors that disrupt flow), and 5 is perfectly fluent (natural, grammatically correct, smooth to read, with idiomatic word choice and no functional imperfections in grammar, coherence, or expression). Assess only linguistic form—such as sentence flow, grammaticality, naturalness of expression, and discourse-level cohesion—including logical progression of ideas, pronominal clarity, and thematic continuity across sentences. Fluency does not require minimalism, elegance, or concision: complex sentences, moderate syntactic density, repetition, and journalistic conventions (e.g., front-loaded facts, passive voice) are compatible with a score of 5 as long as they do not impair readability or create syntactic confusion. A score of 5 should be assigned when the text requires no re-reading for comprehension, meaning is immediately clear, and ideas flow seamlessly—even if phrasing is slightly formal, repetitive, or dense. At level 4, expect rare minor disruptions—such as slightly awkward phrasing or non-idiomatic collocations—that are noticeable but do not impair overall comprehension or require re-reading; only downgrade if these issues momentarily slow understanding or create mild rhythm breaks. At level 2, expect frequent errors that impede understanding but do not render the text incoherent. Do not penalize repetition, redundancy, or structural parallelism unless it creates syntactic confusion, disrupts natural rhythm, or causes referential opacity at scale. Even a factually incorrect or irrelevant sentence can be rated 5 if it is linguistically flawless and discourse-cohesive. Use diagnostic questions: 'Does the sentence require re-reading due to grammatical or syntactic issues?' (yes → lower score), 'Is the meaning clear despite minor awkwardness?' (yes → 4), 'Are errors pervasive and disruptive?' (yes → 2 or below), 'Do ideas flow naturally from one sentence to the next?' (no → consider lowering score), 'Does the text feel choppy or unnatural to read aloud, even if grammatically correct?' (yes → consider 4 or below). Default to 5 if no grammatical errors, incoherence, or functional disruption in flow are present.
- relevance: Rate from 1 to 5 based on how accurately and completely the summary reflects the source text. A 5 means the summary captures all key facts, causal relationships, context, and nuanced details (e.g., direct quotes, agent-event mappings, and secondary but relevant events) without any omission or distortion. Do not assign a 5 if any meaningful detail from the source is missing, even if the summary is factually correct. A 4 requires full factual alignment with only minor omissions or slight emphasis shifts—such as leaving out peripheral context or less central details (e.g., logistical specifics, secondary character roles, or minor statistics)—but must preserve coherent event sequencing, correct causality, and accurate attribution of actions. A score of 4 is inappropriate if the summary misrepresents outcomes, confuses cause and effect, or includes plausible but incorrect narratives. A 3 captures the main topic but misses significant details or context, such as key motivations, consequences, or central quotes. A 2 includes some relevant elements but suffers from factual inaccuracies, topic drift, or hallucinated events. A 1 is mostly or entirely irrelevant, incorrect, or unverifiable. Penalize heavily for hallucinations, misattributed actions, confusion between distinct events (e.g., football vs. basketball), or syntactic and logical incoherence (e.g., garbled event sequencing or nonsense causality). Prioritize factual fidelity and contextual coherence over lexical overlap. When in doubt between two adjacent scores, favor the higher score only if omissions do not affect causal understanding or key agent-event mappings.
- coherence: Rate from 1 to 5 based on the logical flow between ideas, consistent topic progression, and the reader’s ability to infer meaningful connections even without explicit transitional words. Focus on global coherence—whether all parts contribute to a unified narrative or central communicative purpose derived from the source text—over local fluency or grammaticality. A high score (4–5) requires clear logical sequencing, coherent referents, and meaningful causal, temporal, or thematic linkages between ideas; the summary should allow the reader to reconstruct a unified account that reflects the source’s intent. A score of 5 indicates tight integration of ideas with no gaps in logic or progression: zero unresolved referents, no implied but missing causal links, complete preservation of source-based qualifiers, and active progression of ideas—each sentence must introduce new information and build directly on prior content. A score of 4 indicates strong coherence with only one minor weakness in connectivity, emphasis, referential clarity, or progression—no sentence should require external knowledge or guesswork to connect it to the prior idea, and all claims must be clearly grounded in the source. However, two or more minor flaws—such as redundant phrasing, repeated descriptions of the same event without added context, weak or missing causal/temporal links, static progression, or minor disruptions in narrative flow—automatically reduce the score to 3 or below, as they cumulatively demand extra inference and undermine global coherence. A score of 3 indicates moderate coherence: the summary is generally understandable and topically consistent but contains multiple noticeable flaws that prevent progressive development of ideas; it may repeat information, linger on the same point without advancement, or present loosely related sentences that fail the test of 'Would removing any sentence weaken the overall point?' Scores of 1–2 reflect significant gaps in logic, abrupt topic shifts, or failure to maintain thematic and referential fidelity to the source. Assign a score of 1–2 when the summary fabricates events, presents unverified claims as facts, omits critical qualifiers (e.g., 'fears,' 'could be,' 'not confirmed'), or severs logical connections, resulting in a misleading or contradictory account. Additionally, summaries that repeat the same event without progression, present factually accurate but causally isolated sentences, or exhibit structurally fragmented or circular narratives must receive no higher than a 2. Penalize all cases where redundancy, duplication, or lack of forward momentum disrupts narrative unity—even if sentences are individually fluent. To assess, ask: (1) Does each sentence build on or elaborate a prior idea? (2) Would removing any sentence weaken the overall point? (3) Is the core relationship or focus (e.g., father-daughter dynamic, event progression) consistently maintained? (4) Are all claims appropriately qualified and grounded in the source, or do they introduce certainty where none exists? (5) Is new information introduced in each sentence, or is content unnecessarily repeated? (6) Does the summary move the narrative forward, or does it stagnate? Avoid conflating topic consistency with coherence—multiple sentences about the same subject are not coherent unless logically connected and progressively developed. Global coherence is contingent on referential, epistemic, and structural fidelity: even fluent summaries that distort the source’s level of certainty, omit key context, or fail to advance the narrative must receive low scores. Ensure all claims support a unified, truthful, and dynamically unfolding narrative structure.
- consistency: Rate from 1 to 5. A score of 5 means the summary fully aligns with the source text in all key factual dimensions—key events, entities, outcomes, and causal or temporal relationships—without factual contradictions that cannot be resolved by reference to the source text. Prioritize alignment on who did what, when, where, and in what order, ensuring the sequence of events and agency are preserved and that no inversion of cause and effect occurs. Assign a score of 5 when no irreconcilable contradictions exist, even under close scrutiny, and do not withhold a 5 due to minor rephrasing, generalization, or omission of non-core details such as tone, attribution shifts, or peripheral context (e.g., emotional reactions or public opinion), as long as they do not alter the factual narrative. Examples of core factual errors include misassigning actions between agents (e.g., 'the father was frisk prepared' instead of 'the child was frisked') or reversing causal order (e.g., 'B led to A' when the source states 'A led to B'). Reserve a score of 1 for pervasive fabrication, conflation of events, or major contradictions in core facts. Clarify that linguistic variation (e.g., 'relaxing with his dog' vs. 'putting his feet up with his pet') does not constitute inconsistency. Treat the source text’s depiction of temporal progression, event frequency, and causal pacing as canonical, even if unrealistic or dramatized; do not penalize the summary for reflecting narrative choices such as compressed timelines or implausible pacing (e.g., a pregnancy concluding within minutes of screen time) as long as the summary matches the source. Do not penalize for omission of background or reactions unless the summary's version creates a materially different impression of legitimacy, blame, or social consequence that contradicts the source’s full context—for example, describing a controversial billboard as an unambiguous 'tribute' without noting family outrage when the source highlights it. Direct speech or attributed claims must be correctly assigned to the original speaker if the identity affects factual interpretation. A score of 5 should be given confidently when all core facts are preserved accurately, even if expressed differently. Your judgment must be based solely on whether the summary matches the source, not on whether the source itself is plausible.


Running inference on 480 test samples (val=mae, pick=mae)...
Saved: /Users/adivekar/workplace/multitask-llm-as-a-judge/PromptMOO/tests/e2e_outputs/unified/TextGrad-SummEval-02Apr2026-cherrypick-val=mae-pick=mae/run/eval_cherrypick.parquet

================================================================================
RESULTS: Cherry-pick (val=mae, pick=mae)
================================================================================
              Accuracy: avg=0.5656  (fluency=0.8313, relevance=0.3312, coherence=0.2458, consistency=0.8542)  [higher=better]
                   MAE: avg=0.6901  (fluency=0.3187, relevance=0.8771, coherence=1.2188, consistency=0.3458)  [lower=better]
              OffByOne: avg=0.8167  (fluency=0.8875, relevance=0.8271, coherence=0.6646, consistency=0.8875)  [higher=better]
              OffByTwo: avg=0.9370  (fluency=0.9688, relevance=0.9667, coherence=0.8833, consistency=0.9292)  [higher=better]
            OffByThree: avg=0.9906  (fluency=0.9938, relevance=0.9979, coherence=0.9875, consistency=0.9833)  [higher=better]
   SpearmanCorrelation: avg=0.2313  (fluency=0.2765, relevance=0.1892, coherence=0.1712, consistency=0.2883)  [higher=better]
            KendallTau: avg=0.2179  (fluency=0.2690, relevance=0.1712, coherence=0.1519, consistency=0.2793)  [higher=better]


Total time: 12.6 minutes
```
Note that these cherry-picked results are technically invalid...they pick the instructions with the best test-set scores across 3 runs, and then use those. In practice, we cannot do this since we should never look at the test set. However, this provides a good upper bound on what can be achieves with naive combination. Someone suggested an analysis as "how to best combine tasks" which should be a table on its own with this naive strategy as the best? I don't know if previous work studies whether naive combination works.



----


Okay now for further analysis, I ran the following experiment:
```
## RQ3: Process Diagnostics for Multi-Task Textual Gradient Optimization

### Background and Motivation

TextGrad (Yuksekgonul et al., NeurIPS 2024) applies the gradient descent metaphor to prompt optimization: a loss LLM critiques the current prompt's outputs, a gradient LLM converts those critiques into suggested changes (the "textual gradient"), and an optimizer LLM edits the prompt to incorporate those suggestions. When this pipeline operates on a single task, each stage processes one coherent signal. But when multiple evaluation tasks share a single prompt (as in multi-task LLM-as-a-Judge), different decomposition choices create fundamentally different information flows through these stages.

We study five decomposition modes along a spectrum from fully separate to fully combined:

- **Single**: each task optimized in complete isolation (separate runs)
- **SSS** (Separate-Separate-Separate): loss, gradient, and optimizer each operate independently per task, but all tasks coexist in one run
- **SSC** (Separate-Separate-Combined): loss and gradient per task, but a single optimizer receives all task gradients and updates all instructions jointly
- **SCC** (Separate-Combined-Combined): loss per task, but one gradient LLM processes all tasks' feedback together, then one optimizer updates jointly
- **CCC** (Combined-Combined-Combined): all stages operate jointly across all tasks

The key architectural distinction is between modes where the gradient LLM sees one task at a time (Single, SSS, SSC) versus modes where it sees all tasks simultaneously (SCC, CCC). This distinction matters because of CARO's rule dilution finding.

### CARO's Rule Dilution (Pan et al., arXiv 2603.00451)

CARO (Confusion-Aware Rubric Optimization) identifies a failure mode in automatic prompt optimization that they call "rule dilution." From their paper: existing frameworks "aggregate heterogeneous error samples into a composite feedback signal, combining distinct failure types such as hallucination, excessive strictness, and rubric misunderstanding into a single optimization step without separation. This confounding of error types leads to rule dilution. That is, by attempting to address a mixture of conflicting signals simultaneously, the optimizer generates generalized, weak instructions that fail to enforce clear decision boundaries."

CARO demonstrates this for within-task error types (e.g., confusing score 2 with score 3 vs. confusing score 4 with score 5). Our experiments extend this concept to the cross-task dimension: when the gradient LLM processes feedback for fluency, relevance, coherence, and consistency simultaneously (SCC/CCC modes), does it produce diluted gradients that are less focused on each individual task?

### Two Process-Diagnostic Experiments

Both experiments evaluate every (mode, validation gate, run, step, task) combination. Concretely: 5 modes x 2 validation settings (val=mae, val=none) x 3 independent runs x 12 optimization steps x 4 tasks (fluency, relevance, coherence, consistency) for multi-task modes, plus 4 single-task configs x 2 vals x 3 runs x 12 steps x 1 task each. Total: 1440 evaluations per experiment. Each evaluation is one call to Sonnet 4.6 on Amazon Bedrock with `max_tokens=10`, no reasoning, returning only a single integer 1-10.

---

#### Experiment 1: Gradient Specificity (Rule-Dilution Diagnostic)

**What it measures:** How focused each textual gradient is on its target task, versus being diluted with generic advice or advice that belongs to other tasks.

**What it tests:** The CARO rule-dilution hypothesis applied cross-task. If the gradient LLM sees all four tasks at once (SCC/CCC), its output for any single task should be less task-specific than when it processes that task alone (Single/SSS/SSC).

**Prompt skeleton:**

```
You are measuring how focused a piece of textual feedback (called a
"gradient") is on a specific evaluation task, versus being diluted with
generic advice or advice that belongs to other tasks.

The target task is "{task}". The possible tasks are: fluency, relevance,
coherence, consistency.

Rate from 1 to 10 how well this gradient focuses on the "{task}" task.
1 = completely generic or mostly addresses other tasks.
10 = laser-focused on "{task}" with concrete, task-specific fixes.

## The Gradient
{gradient_text}

Respond with ONLY a single integer from 1 to 10. No explanation.
```

**What gets filled in:** `{task}` is one of the four tasks. `{gradient_text}` is the actual textual gradient produced by the gradient LLM at that step for that task, extracted from the step parquet logs. For Single/SSS/SSC modes, this gradient was produced by a gradient LLM call that only saw feedback for the target task. For SCC/CCC modes, the gradient LLM saw feedback for all tasks simultaneously.

**What a low score means:** The gradient contains advice about other tasks (e.g., a "coherence" gradient that opens by discussing fluency and consistency), or is so generic it could apply to any evaluation criterion. This is the direct analog of CARO's rule dilution: heterogeneous signals aggregated into one feedback pass produce generalized, unfocused output.

---

#### Experiment 2: Feedback Adherence (Optimizer Compliance Diagnostic)

**What it measures:** How well the optimizer LLM incorporated the gradient into its revision of the task-specific instructions.

**What it tests:** Whether the optimizer faithfully translates the gradient into instruction edits for the target task. This is the second link in the causal chain: even if the gradient is highly task-specific, the optimizer might ignore it; conversely, high adherence to a diluted gradient still produces weak updates.

**Prompt skeleton:**

```
You are evaluating whether revisions to task-specific instructions correctly
addressed the gradient (suggested changes) that was provided.

The instructions are for an LLM judge that evaluates the "{task}" task.
The Gradient section may contain suggestions about multiple tasks; consider
only suggestions pertaining to "{task}".

Rate from 1 to 10 how well the New Instructions address the Gradient for
the "{task}" task. 1 = completely ignores/contradicts the gradient.
10 = precisely addresses every point while preserving what worked.

## Old Instructions
{old_instruction}

## New Instructions
{new_instruction}

## Gradient (Suggested Changes)
{gradient_text}

Respond with ONLY a single integer from 1 to 10. No explanation.
```

**What gets filled in:** `{task}` is one of the four tasks. `{old_instruction}` is the task-specific instruction before the optimizer edited it. `{new_instruction}` is the instruction after the edit. `{gradient_text}` is the same gradient used in Experiment 1. All three are extracted from the step parquet logs.

**What a low score means:** The optimizer ignored or contradicted the gradient's suggestions — the new instruction doesn't reflect the changes the gradient proposed for this task. Note that for SCC/CCC modes, the gradient itself contains cross-task advice, so the evaluator is instructed to consider only the portions pertaining to the target task.

---

### The Causal Chain These Experiments Probe

Together, these two diagnostics test a two-stage causal story:

1. **Gradient quality** (Experiment 1): Does combining gradient computation across tasks produce diluted, less task-focused gradients? (CARO rule-dilution hypothesis, extended cross-task)

2. **Optimizer compliance** (Experiment 2): Regardless of gradient quality, does the optimizer faithfully incorporate the gradient into instruction edits?

The downstream task performance (Spearman correlation, OffByOne, HVI) is already measured in the main experiments (RQ1/RQ2). These process diagnostics explain *why* certain modes perform differently: if CCC gradients are diluted (low specificity) and the optimizer still follows them (high adherence), then the optimizer is faithfully implementing bad advice — producing instructions that are generalized and weak, exactly as CARO predicts.

### Output Format

Both experiments produce a parquet file with one row per (run_name, mode, val, run_id, step, task) containing the integer score and raw response. The analysis prints aggregate tables (Mode x Val), per-task breakdowns, and step-wise pivot tables showing the score trajectory across all 12 optimization steps for each mode.
```
Here are the results:
```
======================================================================
Gradient Specificity — 1440 evaluations, 1440 valid scores
Score range [1, 10], mean 6.90
======================================================================

--- Gradient Specificity: Mode x Val (mean ± std, averaged over runs) ---
             mean   std  count
mode   val
Single mae   9.02  0.32    144
       none  8.96  0.54    144
SSS    mae   9.04  0.41    144
       none  9.03  0.48    144
SSC    mae   9.06  0.42    144
       none  9.06  0.35    144
SCC    mae   3.69  1.46    144
       none  3.67  1.46    144
CCC    mae   3.67  1.63    144
       none  3.78  1.63    144

--- Gradient Specificity: Mode x Val x Task ---
                         mean   std
mode   val  task
Single mae  coherence    9.08  0.37
            consistency  9.00  0.00
            fluency      9.06  0.33
            relevance    8.94  0.41
       none coherence    9.14  0.42
            consistency  9.00  0.00
            fluency      8.75  0.84
            relevance    8.94  0.47
SSS    mae  coherence    9.11  0.40
            consistency  9.03  0.29
            fluency      8.97  0.51
            relevance    9.06  0.41
       none coherence    9.06  0.47
            consistency  9.06  0.47
            fluency      9.06  0.41
            relevance    8.97  0.56
SSC    mae  coherence    9.08  0.50
            consistency  9.00  0.53
            fluency      9.00  0.24
            relevance    9.14  0.35
       none coherence    9.11  0.32
            consistency  9.06  0.53
            fluency      9.03  0.29
            relevance    9.03  0.17
SCC    mae  coherence    4.75  1.71
            consistency  2.50  0.70
            fluency      3.19  0.82
            relevance    4.33  1.15
       none coherence    4.94  1.55
            consistency  2.67  0.53
            fluency      2.75  0.69
            relevance    4.33  1.24
CCC    mae  coherence    5.08  1.89
            consistency  2.31  0.58
            fluency      3.14  0.76
            relevance    4.17  1.38
       none coherence    5.06  1.67
            consistency  2.39  0.73
            fluency      3.28  1.11
            relevance    4.42  1.38

--- Gradient Specificity: Step-wise scores for val=mae (mean over runs x tasks) ---
mode  Single   SSS   SSC   SCC   CCC
step
1       9.00  8.75  8.83  3.75  3.75
2       8.83  9.08  9.00  3.83  4.17
3       9.08  9.00  9.08  3.58  3.50
4       9.08  9.00  9.33  3.58  3.75
5       9.08  9.25  8.92  3.50  3.42
6       9.00  9.08  9.00  3.50  3.42
7       9.00  8.92  9.00  3.58  2.92
8       9.17  8.83  9.00  3.58  3.42
9       9.08  8.92  9.25  4.08  3.67
10      9.00  9.25  9.17  4.00  4.00
11      8.92  9.08  8.92  3.42  3.92
12      9.00  9.33  9.17  3.92  4.17

--- Gradient Specificity: Step-wise scores for val=mae, per task (mean over runs) ---

  Task: coherence
mode  Single   SSS   SSC   SCC   CCC
step
1       9.00  8.67  8.33  3.33  3.33
2       8.67  9.33  9.00  4.67  5.00
3       9.33  9.00  9.00  5.33  4.67
4       9.00  9.00  9.67  5.00  5.67
5       9.33  9.33  9.00  3.00  3.00
6       9.00  9.00  9.00  3.67  4.00
7       9.00  9.00  9.67  3.00  3.00
8       9.33  9.00  9.00  4.33  4.67
9       9.33  9.00  9.33  6.00  7.00
10      9.00  9.33  9.00  8.33  8.67
11      9.00  9.33  8.67  5.00  5.67
12      9.00  9.33  9.33  5.33  6.33

  Task: consistency
mode  Single   SSS   SSC   SCC   CCC
step
1        9.0  9.00  9.00  2.33  1.67
2        9.0  9.00  9.00  2.00  2.00
3        9.0  9.00  9.33  2.67  2.33
4        9.0  9.00  9.00  2.67  3.00
5        9.0  9.00  8.67  2.67  2.00
6        9.0  9.00  9.00  2.00  2.33
7        9.0  9.00  8.33  3.00  2.00
8        9.0  8.67  9.00  3.00  2.67
9        9.0  9.00  9.33  3.33  2.33
10       9.0  9.67  9.33  2.00  2.33
11       9.0  9.00  9.00  2.00  3.00
12       9.0  9.00  9.00  2.33  2.00

  Task: fluency
mode  Single   SSS   SSC   SCC   CCC
step
1       9.00  8.33  8.67  4.00  4.00
2       9.00  9.00  9.00  3.33  3.67
3       9.00  9.00  9.00  3.00  3.67
4       9.33  9.00  9.33  2.33  2.33
5       9.00  9.33  9.00  4.67  4.00
6       9.00  9.00  9.00  3.33  3.00
7       9.33  9.00  9.00  3.33  3.33
8       9.33  8.67  9.00  3.00  3.00
9       9.00  9.00  9.00  3.33  2.33
10      9.00  9.00  9.00  2.67  2.33
11      8.67  8.67  9.00  2.67  3.00
12      9.00  9.67  9.00  2.67  3.00

  Task: relevance
mode  Single   SSS   SSC   SCC   CCC
step
1       9.00  9.00  9.33  5.33  6.00
2       8.67  9.00  9.00  5.33  6.00
3       9.00  9.00  9.00  3.33  3.33
4       9.00  9.00  9.33  4.33  4.00
5       9.00  9.33  9.00  3.67  4.67
6       9.00  9.33  9.00  5.00  4.33
7       8.67  8.67  9.00  5.00  3.33
8       9.00  9.00  9.00  4.00  3.33
9       9.00  8.67  9.33  3.67  3.00
10      9.00  9.00  9.33  3.00  2.67
11      9.00  9.33  9.00  4.00  4.00
12      9.00  9.33  9.33  5.33  5.33

--- Gradient Specificity: Step-wise scores for val=none (mean over runs x tasks) ---
mode  Single   SSS   SSC   SCC   CCC
step
1       8.83  8.50  8.67  3.58  3.83
2       8.92  9.25  9.00  3.75  3.75
3       8.83  9.00  9.08  3.83  3.67
4       9.00  8.92  9.00  3.58  3.42
5       8.83  9.25  9.08  3.33  3.92
6       9.08  9.08  9.08  3.58  3.92
7       9.08  9.25  9.08  3.25  3.42
8       9.25  9.08  9.00  3.83  3.58
9       9.08  9.25  9.25  3.92  3.92
10      9.08  8.83  9.17  3.58  3.83
11      8.75  9.00  9.08  4.08  3.83
12      8.75  9.00  9.17  3.75  4.33

--- Gradient Specificity: Step-wise scores for val=none, per task (mean over runs) ---

  Task: coherence
mode  Single   SSS   SSC   SCC   CCC
step
1       8.67  8.67  9.00  3.33  3.00
2       9.00  9.33  9.00  4.67  4.33
3       9.00  9.00  9.00  6.00  6.33
4       9.33  8.67  9.00  5.67  5.00
5       9.00  9.33  9.00  3.67  4.33
6       9.33  9.33  9.33  4.00  7.00
7       9.00  9.33  9.00  3.00  3.00
8       9.67  9.00  9.00  5.67  5.00
9       9.33  9.33  9.33  6.33  5.00
10      9.33  9.00  9.67  7.33  7.67
11      9.00  8.67  9.00  5.67  5.00
12      9.00  9.00  9.00  4.00  5.00

  Task: consistency
mode  Single   SSS   SSC   SCC   CCC
step
1        9.0  8.33  8.00  2.67  1.67
2        9.0  9.67  9.00  2.67  2.00
3        9.0  9.00  9.33  2.33  2.67
4        9.0  9.00  9.00  3.00  3.00
5        9.0  9.00  9.00  2.33  2.67
6        9.0  9.00  9.00  2.00  2.33
7        9.0  9.00  9.33  3.00  3.00
8        9.0  9.00  9.00  2.67  2.67
9        9.0  9.67  9.67  3.00  2.00
10       9.0  9.00  9.00  2.33  2.00
11       9.0  9.00  9.00  3.33  2.67
12       9.0  9.00  9.33  2.67  2.00

  Task: fluency
mode  Single   SSS   SSC   SCC   CCC
step
1       9.00  8.67  8.67  3.00  4.00
2       8.67  9.00  9.00  3.00  3.33
3       8.33  9.00  9.00  3.33  2.67
4       8.67  9.00  9.00  2.00  2.33
5       9.00  9.33  9.33  3.67  4.00
6       8.67  9.00  9.00  3.33  2.00
7       9.33  9.00  9.00  2.33  4.00
8       9.33  9.33  9.00  2.67  3.00
9       9.00  9.00  9.00  2.33  4.33
10      9.00  9.00  9.00  2.00  2.67
11      8.00  9.33  9.33  2.67  3.00
12      8.00  9.00  9.00  2.67  4.00

  Task: relevance
mode  Single   SSS   SSC   SCC   CCC
step
1       8.67  8.33  9.00  5.33  6.67
2       9.00  9.00  9.00  4.67  5.33
3       9.00  9.00  9.00  3.67  3.00
4       9.00  9.00  9.00  3.67  3.33
5       8.33  9.33  9.00  3.67  4.67
6       9.33  9.00  9.00  5.00  4.33
7       9.00  9.67  9.00  4.67  3.67
8       9.00  9.00  9.00  4.33  3.67
9       9.00  9.00  9.00  4.00  4.33
10      9.00  8.33  9.00  2.67  3.00
11      9.00  9.00  9.00  4.67  4.67
12      9.00  9.00  9.33  5.67  6.33


======================================================================
Feedback Adherence — 1440 evaluations, 1440 valid scores
Score range [1, 10], mean 8.23
======================================================================

--- Feedback Adherence: Mode x Val (mean ± std, averaged over runs) ---
             mean   std  count
mode   val
Single mae   8.70  0.47    144
       none  8.53  0.60    144
SSS    mae   8.84  0.44    144
       none  8.72  0.54    144
SSC    mae   7.94  0.80    144
       none  7.83  0.78    144
SCC    mae   8.08  1.03    144
       none  7.76  1.49    144
CCC    mae   7.90  1.62    144
       none  8.01  1.28    144

--- Feedback Adherence: Mode x Val x Task ---
                         mean   std
mode   val  task
Single mae  coherence    8.81  0.40
            consistency  8.67  0.48
            fluency      8.78  0.42
            relevance    8.56  0.56
       none coherence    8.67  0.48
            consistency  8.58  0.55
            fluency      8.44  0.69
            relevance    8.42  0.65
SSS    mae  coherence    8.89  0.32
            consistency  8.72  0.51
            fluency      8.83  0.56
            relevance    8.92  0.28
       none coherence    8.72  0.45
            consistency  8.86  0.35
            fluency      8.61  0.73
            relevance    8.67  0.53
SSC    mae  coherence    7.97  0.84
            consistency  8.00  0.76
            fluency      7.81  0.79
            relevance    8.00  0.83
       none coherence    7.86  0.83
            consistency  8.00  0.68
            fluency      7.81  0.79
            relevance    7.64  0.80
SCC    mae  coherence    8.11  0.57
            consistency  7.83  1.50
            fluency      8.31  1.21
            relevance    8.06  0.41
       none coherence    7.67  1.04
            consistency  7.86  1.61
            fluency      7.64  2.24
            relevance    7.86  0.59
CCC    mae  coherence    8.11  0.57
            consistency  8.11  1.94
            fluency      7.47  2.44
            relevance    7.89  0.67
       none coherence    8.22  0.54
            consistency  7.78  2.07
            fluency      8.36  1.15
            relevance    7.69  0.71

--- Feedback Adherence: Step-wise scores for val=mae (mean over runs x tasks) ---
mode  Single   SSS   SSC   SCC   CCC
step
1       8.92  8.92  8.17  8.42  7.42
2       8.92  8.67  8.58  8.17  8.17
3       8.67  9.00  8.17  7.42  8.08
4       8.83  8.92  7.83  8.00  8.17
5       8.75  9.00  7.92  8.17  8.08
6       8.67  8.92  8.25  8.17  8.33
7       8.83  8.83  8.00  8.00  7.92
8       8.50  8.75  7.25  7.08  8.17
9       8.75  8.83  7.67  8.42  7.50
10      8.58  9.00  7.75  8.83  7.67
11      8.50  8.42  7.92  7.92  7.50
12      8.50  8.83  7.83  8.33  7.75

--- Feedback Adherence: Step-wise scores for val=mae, per task (mean over runs) ---

  Task: coherence
mode  Single   SSS   SSC   SCC   CCC
step
1       9.00  9.00  8.67  9.00  8.33
2       9.00  9.00  8.67  8.00  8.33
3       9.00  9.00  8.33  8.33  8.33
4       9.00  8.67  7.67  8.00  8.00
5       8.67  9.00  7.67  8.00  7.67
6       8.67  9.00  8.67  8.00  7.67
7       9.00  9.00  7.67  7.67  8.33
8       9.00  9.00  6.67  7.67  8.00
9       9.00  8.67  8.33  8.67  8.67
10      8.67  9.00  8.00  8.33  8.67
11      8.67  8.67  7.33  7.67  7.67
12      8.00  8.67  8.00  8.00  7.67

  Task: consistency
mode  Single   SSS   SSC   SCC   CCC
step
1       9.00  8.67  8.33  8.00  5.67
2       8.67  8.00  8.67  8.33  8.33
3       8.33  9.00  8.33  6.67  8.33
4       8.67  9.00  8.00  7.67  8.33
5       9.00  9.00  8.00  7.67  8.33
6       8.33  8.67  7.67  8.33  8.67
7       8.33  8.67  7.67  8.00  8.00
8       8.67  8.67  7.67  4.67  9.00
9       9.00  8.67  7.67  8.33  8.33
10      9.00  9.00  8.00  9.67  7.00
11      8.33  8.33  8.00  7.67  8.00
12      8.67  9.00  8.00  9.00  9.33

  Task: fluency
mode  Single   SSS   SSC   SCC   CCC
step
1       9.00  9.00  8.00  8.67  8.67
2       9.00  8.67  8.33  8.33  8.33
3       8.67  9.00  8.00  6.67  8.00
4       8.67  9.00  7.67  8.00  7.67
5       9.00  9.00  8.33  8.67  8.33
6       9.00  9.00  8.33  8.00  8.33
7       9.00  9.00  8.33  8.33  8.00
8       8.67  8.67  7.67  8.33  8.00
9       9.00  9.00  7.00  8.67  5.33
10      8.67  9.00  7.33  9.33  7.00
11      8.33  7.67  7.67  8.00  6.00
12      8.33  9.00  7.00  8.67  6.00

  Task: relevance
mode  Single   SSS   SSC   SCC   CCC
step
1       8.67  9.00  7.67  8.00  7.00
2       9.00  9.00  8.67  8.00  7.67
3       8.67  9.00  8.00  8.00  7.67
4       9.00  9.00  8.00  8.33  8.67
5       8.33  9.00  7.67  8.33  8.00
6       8.67  9.00  8.33  8.33  8.67
7       9.00  8.67  8.33  8.00  7.33
8       7.67  8.67  7.00  7.67  7.67
9       8.00  9.00  7.67  8.00  7.67
10      8.00  9.00  7.67  8.00  8.00
11      8.67  9.00  8.67  8.33  8.33
12      9.00  8.67  8.33  7.67  8.00

--- Feedback Adherence: Step-wise scores for val=none (mean over runs x tasks) ---
mode  Single   SSS   SSC   SCC   CCC
step
1       8.83  8.75  8.08  8.00  8.25
2       8.67  9.00  8.58  7.92  8.25
3       8.50  9.00  7.92  8.33  7.75
4       8.42  8.58  8.17  7.17  7.83
5       8.33  8.83  7.58  7.67  8.33
6       8.42  8.42  7.25  8.08  9.08
7       8.42  8.92  8.08  8.00  8.42
8       8.50  8.58  7.67  8.00  7.58
9       8.33  8.75  7.58  7.00  7.67
10      8.58  8.67  7.83  8.83  8.33
11      8.83  8.33  7.67  7.42  7.33
12      8.50  8.75  7.50  6.67  7.33

--- Feedback Adherence: Step-wise scores for val=none, per task (mean over runs) ---

  Task: coherence
mode  Single   SSS   SSC   SCC   CCC
step
1       8.67  8.67  9.00  7.67  8.33
2       8.67  9.00  8.67  8.00  8.67
3       9.00  9.00  8.00  8.00  8.33
4       8.33  8.67  8.33  7.67  8.00
5       8.33  9.00  7.67  7.33  7.67
6       8.33  8.00  6.67  8.00  8.67
7       8.67  8.67  8.00  8.00  8.33
8       8.67  9.00  7.67  8.00  8.33
9       9.00  8.67  7.33  7.67  7.67
10      9.00  9.00  8.00  8.00  8.67
11      9.00  8.33  7.67  6.33  8.00
12      8.33  8.67  7.33  7.33  8.00

  Task: consistency
mode  Single   SSS   SSC   SCC   CCC
step
1       8.67  8.33  8.33  8.33  8.00
2       9.00  9.00  9.00  8.00  8.00
3       8.67  9.00  8.00  8.33  8.00
4       8.33  9.00  8.33  8.33  8.00
5       8.33  9.00  8.00  7.33  9.00
6       8.67  8.67  7.33  7.67  9.67
7       8.00  9.00  8.00  8.33  9.33
8       8.67  8.67  8.33  8.00  6.67
9       8.33  9.00  7.67  6.67  7.33
10      9.00  8.67  7.67  9.33  8.33
11      8.67  9.00  8.00  7.67  5.67
12      8.67  9.00  7.33  6.33  5.33

  Task: fluency
mode  Single   SSS   SSC    SCC   CCC
step
1       9.00  9.00  8.33   8.33  8.67
2       8.00  9.00  8.33   8.00  8.33
3       8.00  9.00  8.00   9.00  7.67
4       8.33  8.33  8.33   4.67  8.00
5       8.67  8.67  7.33   8.00  9.00
6       8.67  8.33  7.33   8.00  9.33
7       8.67  9.00  7.67   8.00  8.00
8       8.00  8.00  7.00   8.00  7.67
9       8.00  8.67  7.67   5.67  8.00
10      8.67  8.67  8.00  10.00  9.33
11      8.67  8.00  7.67   8.00  7.67
12      8.67  8.67  8.00   6.00  8.67

  Task: relevance
mode  Single   SSS   SSC   SCC   CCC
step
1       9.00  9.00  6.67  7.67  8.00
2       9.00  9.00  8.33  7.67  8.00
3       8.33  9.00  7.67  8.00  7.00
4       8.67  8.33  7.67  8.00  7.33
5       8.00  8.67  7.33  8.00  7.67
6       8.00  8.67  7.67  8.67  8.67
7       8.33  9.00  8.67  7.67  8.00
8       8.67  8.67  7.67  8.00  7.67
9       8.00  8.67  7.67  8.00  7.67
10      7.67  8.33  7.67  8.00  7.00
11      9.00  8.00  7.33  7.67  8.00
12      8.33  8.67  7.33  7.00  7.33
```
Restate the current claims.
How do the results above strengthen/weaken these claims? Are there new supporing claims or are they orthogonal? Wear the hat of a critical reviewer.