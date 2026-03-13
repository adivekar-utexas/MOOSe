# PromptMOO: ACL 2026 System Demo Paper Plan

## Meta-Information
- **Target Venue:** ACL 2026 System Demonstration Track
- **Submission Deadline:** Friday February 27, 2026
- **Page Limit:** 6 pages (+ unlimited references + 2-page appendix)
- **Review Type:** Single-blind (author names visible)
- **Mandatory Artifacts:** Paper (PDF), Demo Video (≤2.5 min), Live Demo URL or Installable Package
- **Presentation:** Live demo session with poster at ACL 2026, San Diego, July 2-7, 2026

---

## Proposed Title Options
1. **PromptMOO: A Modular Framework for Multi-Task Prompt Optimization with Textual Gradients**
2. **PromptMOO: Multi-Objective Prompt Optimization for LLM-as-a-Judge Systems**
3. **PromptMOO: Unified Multi-Task Prompt Optimization via TextGrad, OPRO, and GPO**

> **Recommendation:** Option 1 or 2. The title should convey (a) the system name, (b) "multi-task" or "multi-objective", and (c) "prompt optimization." Avoid listing algorithm names in the title; save that for the abstract/intro.

---

## Value Proposition Archetype

**Primary: Unifier + Gap-Filler (hybrid)**

- **Unifier:** "Existing prompt optimization algorithms (TextGrad, OPRO, GPO) are implemented as standalone, incompatible systems. PromptMOO unifies them under a common 4-step optimization loop (Predict → Compute Loss → Compute Gradient → Optimize Prompt), enabling fair comparison and modular composition."
- **Gap-Filler (REFINED):** "Multi-objective prompt optimization exists (MOPO uses NSGA-II, MORL-Prompt uses RL, GEPA uses Pareto selection), but these rely on evolutionary search or RL requiring large populations. Meanwhile, the more sample-efficient gradient-based optimizers (TextGrad, OPRO, GPO) remain single-objective. No framework extends gradient-based prompt optimization to the multi-task case via per-task loss/gradient decomposition."

> **KEY POSITIONING (updated after deep literature review):**
> - GPO is AAAI 2025 (not just arXiv 2024). Its ablation findings are important context: reflection hurts (+31% without vs. +26% with), retrieval > recency (+15%), generation > editing (+36%), cosine decay (+10%).
> - GEPA (ICLR 2026 Oral) is the current SOTA. Uses Pareto selection over per-instance performance. Supports multi-metric via explicit ASI configuration.
> - MOPO (COLING 2025) showed multi-objective is "nearly free" (1-2pp trade-off per objective). This SUPPORTS our thesis.
> - MORL-Prompt (EMNLP 2024) identified "objective collapse" when averaging rewards.
> - TextGrad is NeurIPS 2024 (not just arXiv). Chain rule limitations are important context.
> - The APO taxonomy (Ramnath et al., EMNLP 2025) has 4 paradigms: generate-and-select, textual gradients, evolutionary, multi-objective. PromptMOO bridges paradigms 2-3 with paradigm 4.
> - DSPy/MIPROv2, TextGrad, and TRACE all lack native multi-objective support (confirmed in _08-frameworks.qmd).

> **Framing reference:** Follow the "Introduction Formula" from `_04-framing-value-proposition.qmd` — Context → Gap → Bridge → Contributions → Availability.

---

## Page Budget

| Section | Pages | Content |
|---|---|---|
| Introduction | 1.0-1.25 | Problem, gap, bridge, 4-5 contribution bullets, GitHub link |
| System Architecture | 2.0-2.25 | Architecture diagram, 5 modular components, code snippet, 1-2 screenshots |
| Evaluation | 1.0-1.25 | Multi-task experiments (SummEval, WildGuard, BRIGHTER), gradient conflict analysis |
| Related Work | 0.5-0.75 | Comparison table vs DSPy, TextGrad, OPRO, EvoPrompt, MOPO |
| Conclusion | 0.25 | Summary + future directions |
| Limitations + Ethics | 0.5 | API dependency, cost, LLM bias (not counted in page limit) |
| **Total** | **~5.0-5.75 + 0.5** | Leaves room for figures, tables, whitespace |

> **Reference:** Page budget template from `_03-anatomy-of-a-demo-paper.qmd` and the "Quick Reference" table in `_99-closing.qmd`.

---

## Key Academic References to Cite

### Prompt Optimization Algorithms (implemented in PromptMOO)
1. **OPRO** — Yang et al. (2023), "Large Language Models as Optimizers" (arXiv:2309.03409)
2. **TextGrad** — Yuksekgonul et al. (2024), "TextGrad: Automatic Differentiation via Text" (arXiv:2406.07496)
3. **GPO** — Tang et al. (2024), "Unleashing the Potential of Large Language Models as Prompt Optimizers" (arXiv:2402.17564)
4. **ProTeGi** — Pryzant et al. (2023), "Automatic Prompt Optimization with Gradient Descent and Beam Search"
5. **APE** — Zhou et al. (2022), "Large Language Models Are Human-Level Prompt Engineers"

### Multi-Objective Prompt Optimization
6. **MOPO** — Multi-Objective Prompt Optimization for Affective Text Generation (COLING 2024)
7. **MOPrompt** — Multi-objective Semantic Evolution for Prompt Optimization (arXiv:2408.01541)
8. **Pareto Prompt Optimization** — (OpenReview)
9. **EvoPrompt** — Connecting Large Language Models with Evolutionary Algorithms (arXiv:2309.08532)
10. **SAMMO** — Schnabel & Neville (2024), Symbolic Prompt Program Search

### Multi-Task Learning and MOO
11. **MTL as MOO** — Sener & Koltun (2018), "Multi-Task Learning as Multi-Objective Optimization"
12. **NSGA-II** — Deb et al. (2002)

### LLM-as-a-Judge
13. **Zheng et al.** — "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena"
14. **SummEval** — Fabbri et al. (2021), "SummEval: Reevaluating Summarization Evaluation"

### System/Framework Papers (for positioning)
15. **DSPy** — Khattab et al. (2023), "DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines"
16. **LangChain** — Chase (2022)
17. **LiteLLM** — BerriAI (2023)

### Dependencies
18. **Morphic** — (your own library, cite as software)
19. **Concurry** — (your own library, cite as software)

---

## Section 1: Introduction (~1.0-1.25 pages)

### Goal
Establish that multi-task prompt optimization is an important, understudied problem; that existing tools handle only single-task optimization; and that PromptMOO fills this gap with a unified, modular framework.

### Writing Guide References
- **Primary:** `AI-Learning-Gems/Research-Writing/System-Demo-papers/System-Demo-papers/_04-framing-value-proposition.qmd` — The "Introduction Formula" (Context → Gap → Bridge → Contributions → Availability) and the four value proposition archetypes.
- **Structure:** `AI-Learning-Gems/Research-Writing/System-Demo-papers/System-Demo-papers/_03-anatomy-of-a-demo-paper.qmd` — Section on "The Introduction (1-1.5 pages)" with the 5 things it must accomplish.
- **Tone/style:** `AI-Learning-Gems/Research-Writing/System-Demo-papers/System-Demo-papers/_02-what-is-a-demo-paper.qmd` — Understanding that the contribution is the system artifact, not algorithmic novelty.

### Example Papers to Emulate
- **Fabricator** (arXiv:2309.09582) — "Limitations. To close this gap, we present..." pattern. Source: `AI-Learning-Gems/sources/arxiv-2309.09582/paper.html`
- **LlamaFactory** (arXiv:2403.13372) — Unifier archetype: "lacking a systematic framework that adapts and unifies these methods." Source: `AI-Learning-Gems/sources/arxiv-2403.13372/paper.html`
- **AutoGen Studio** (arXiv:2408.15247) — Democratizer: "significant barriers to entry." Source: `AI-Learning-Gems/sources/arxiv-2408.15247/paper.html`

### Content Outline (Paragraph by Paragraph)

**Paragraph 1 — Context: Prompt Optimization Matters (3-4 sentences)**
- LLMs are now the dominant paradigm; prompt quality critically determines output quality.
- Automated prompt optimization (APO) has emerged: OPRO, TextGrad, GPO, DSPy/MIPRO.
- Cite the formal objective: ρ_opt = argmax E[f(M_task(ρ ⊕ x))].
- Reference: `AI-Learning-Gems/Prompt-Optimization/Automated Prompt Optimization - From Heuristics to Gradients.md` (Equation 1 and surrounding discussion).

**Paragraph 2 — Context: Real-World Tasks Are Multi-Objective (3-4 sentences)**
- Real applications require prompts that perform well on multiple criteria simultaneously.
- Example: LLM-as-a-Judge must evaluate coherence, fluency, relevance, and consistency in a single prompt.
- Multi-objective optimization is well-studied in ML (Pareto optimality, NSGA-II), but prompt optimization literature overwhelmingly assumes single objectives.
- Reference: `AI-Learning-Gems/Prompt-Optimization/Multi-Objective Prompt Optimization for Large Language Models.md` (Section "From Single-Objective to Multi-Objective").

**Paragraph 3 — The Gap (1 paragraph, explicit "However" transition)**
- "However, existing prompt optimization tools and algorithms operate exclusively in the single-task setting."
- TextGrad, OPRO, GPO each optimize one objective function. DSPy compiles single-objective pipelines.
- The few works on multi-objective prompt optimization (MOPO, MOPrompt) use evolutionary algorithms (NSGA-II) that require hundreds of LLM evaluations per generation — prohibitively expensive.
- No open-source framework exists that (a) extends gradient-based prompt optimizers to the multi-task case, or (b) provides a unified platform for comparing optimization algorithms in the multi-task setting.
- Reference: `AI-Learning-Gems/Prompt-Optimization/Multi-Objective Prompt Optimization for Large Language Models.md` (Section "Methods" — all use evolutionary algorithms).

**Paragraph 4 — The Bridge (1 paragraph)**
- "To address this gap, we present PromptMOO, an open-source Python framework for multi-task prompt optimization that unifies TextGrad, OPRO, and GPO under a common 4-step optimization loop."
- PromptMOO decomposes multi-task optimization into per-task loss computation and per-task gradient computation, then jointly updates a shared prompt template — extending single-task gradient-based optimizers to the multi-objective case without requiring evolutionary search.
- Reference: `PromptMOO/src/prompt_moo/algorithm.py` (the 4-step loop in `PromptAlgorithm.train()`).

**Paragraph 5 — Contribution Bullets (4-5 bullets)**
1. We introduce PromptMOO, an open-source framework that unifies TextGrad, OPRO, and GPO under a modular 4-step optimization loop supporting both single-task and multi-task prompt optimization.
2. We propose a multi-task extension of gradient-based prompt optimization: per-task loss/gradient decomposition with joint prompt update, avoiding the combinatorial cost of evolutionary methods.
3. We provide a configurable experiment grid enabling systematic ablation over algorithms, datasets, LLMs, and hyperparameters from a single codebase.
4. We evaluate on three multi-task benchmarks (SummEval with 4 tasks, WildGuard with 3 tasks, BRIGHTER with 5 tasks) and introduce a gradient similarity analysis that quantifies inter-task optimization conflicts.
5. PromptMOO is available at [GitHub URL] under the MIT license.

### Codebase Files to Reference
- `PromptMOO/src/prompt_moo/algorithm.py` — The 4-step loop (lines 74-279), OPRO/GPO/TextGrad subclasses
- `PromptMOO/src/prompt_moo/__init__.py` — Public API showing all exported components
- `PromptMOO/src/prompt_moo/prompt_template_utils.py` — `MultiObjectivePromptTemplate` vs `UniObjectivePromptTemplate`

---

## Section 2: System Architecture (~2.0-2.25 pages)

### Goal
This is the heart of the paper. Convince the reviewer that PromptMOO is a well-designed, modular, non-trivial system. Show the 4-step optimization loop, the pluggable component architecture, the multi-task prompt template design, and the infrastructure layer (LLM workers, observability).

### Writing Guide References
- **Primary:** `AI-Learning-Gems/Research-Writing/System-Demo-papers/System-Demo-papers/_05-system-architecture.qmd` — Architecture diagram best practices, modular component descriptions, code snippets, screenshots, and the "Just API Calls" problem.
- **Structure:** `_03-anatomy-of-a-demo-paper.qmd` — "The System Architecture (2-2.5 pages)" subsection.

### Example Papers to Emulate
- **Fabricator** (arXiv:2309.09582) — "Generation Workflows → Classes and Concepts → Example Script" structure. Conceptual first, then implementation.
- **LlamaFactory** (arXiv:2403.13372) — Layered architecture with 5 modules (Model Loader → Data Worker → Trainer → Utilities → LlamaBoard).
- **TextAttack** (arXiv:2005.05909) — 4-component abstract framework (goal function, constraints, transformation, search method).

### Content Outline

#### 2.1 Architecture Diagram (THE most important figure — ~0.5 pages)

**Diagram Style:** Pipeline/flowchart (like Fabricator), showing the iterative 4-step loop.

**What to show:**
```
                    ┌──────────────────────────────────┐
                    │     Prompt Template (Multi-Task)  │◄──────────────────┐
                    │  skeleton + Dict[Task, Instruction]│                   │
                    └──────────┬───────────────────────┘                   │
                               │                                            │
                    ┌──────────▼───────────────────────┐                   │
                    │  Step 1: Task Predictor           │                   │
                    │  Batch + Template → Predictions   │                   │
                    │  (via Task LLM)                   │                   │
                    └──────────┬───────────────────────┘                   │
                               │                                            │
                    ┌──────────▼───────────────────────┐                   │
                    │  Step 2: Loss Computer            │                   │
                    │  Predictions + GT → Per-Task      │                   │
                    │  Feedback (Numeric + Textual)     │                   │
                    │  (via Loss LLM, optional)         │                   │
                    └──────────┬───────────────────────┘                   │
                               │                                            │
                    ┌──────────▼───────────────────────┐                   │
                    │  Step 3: Gradient Computer        │                   │
                    │  Feedback → Per-Task Text         │                   │
                    │  Gradients (via Gradient LLM)     │                   │
                    └──────────┬───────────────────────┘                   │
                               │                                            │
                    ┌──────────▼───────────────────────┐                   │
                    │  Step 4: Prompt Optimizer         │                   │
                    │  Gradients + History → New        │                   │
                    │  Prompt Template                  │───────────────────┘
                    │  (via Optimizer LLM)              │
                    └──────────────────────────────────┘
```

**Design notes:**
- Use color coding: blue for data flow, green for LLM calls, orange for algorithm-specific components.
- Show multi-task aspect: per-task loss/gradient branches converging at the optimizer.
- Show the 3 algorithm variants (OPRO, GPO, TextGrad) as swappable components via a Registry icon.
- Reference the existing ASCII diagram: `PromptMOO/drafts/System-Demo-paper/system-diagram-parts-ascii.txt`
- Create using draw.io or TikZ. Aim for 5-10 labeled boxes with clear arrows.

#### 2.2 The 4-Step Optimization Loop (~0.5 pages)

Describe the core abstraction that all three algorithms share:

1. **Predict** (`TaskPredictor`): Takes a batch of dataset samples and the current `PromptTemplate`, sends each to the task LLM, collects per-task outputs.
2. **Compute Losses** (`LossComputer`): Compares predictions against ground truths. Produces `NumericFeedback` (accuracy, F1, LCE) and/or `TextualFeedback` (LLM-generated critique). Loss type varies by algorithm.
3. **Compute Gradients** (`GradientComputer`): Transforms feedback into `TextGradient` — natural-language improvement suggestions. For OPRO, this is trivial (score summary); for TextGrad/GPO, this involves an LLM call.
4. **Optimize Prompt** (`PromptOptimizer`): Takes gradients + algorithm-specific history, generates a meta-prompt, calls the optimizer LLM, and produces an updated `PromptTemplate`.

**Key design point:** Each step is an abstract base class with a Morphic `Registry`, so algorithm-specific implementations are swapped by name string (e.g., `LossComputer.of("opro")` vs `LossComputer.of("textgrad")`).

**Codebase files:**
- `PromptMOO/src/prompt_moo/algorithm.py` — `PromptAlgorithm.train()` method (lines 74-279)
- `PromptMOO/src/prompt_moo/task_predictor.py` — `StandardTaskPredictor.predict()`
- `PromptMOO/src/prompt_moo/loss_computer.py` — `OPROLossComputer`, `GPOLossComputer`, `TextGradLossComputer`
- `PromptMOO/src/prompt_moo/gradient_computer.py` — `OPROGradientComputer`, `GPOGradientComputer`, `TextGradGradientComputer`
- `PromptMOO/src/prompt_moo/prompt_optimizer.py` — `OPROOptimizer`, `GPOOptimizer`, `TextGradOptimizer`

#### 2.3 Multi-Task Prompt Templates (~0.25 pages)

**The critical multi-task design:**
- `UniObjectivePromptTemplate`: skeleton + single instruction string (for single-task)
- `MultiObjectivePromptTemplate`: skeleton + `List[Task]` + `Dict[Task, str]` mapping each task to its own instruction. The optimizer updates each task's instruction independently but within the same prompt.
- This allows studying task interactions: does optimizing for coherence help or hurt fluency?

**Codebase files:**
- `PromptMOO/src/prompt_moo/prompt_template_utils.py` — `MultiObjectivePromptTemplate` class
- `PromptMOO/src/prompt_moo/data_structures.py` — `Task` class (hashed by `task_name`)

#### 2.4 Algorithm Variants (~0.5 pages)

Show how the 3 algorithms differ within the shared framework:

| Component | OPRO | GPO | TextGrad |
|---|---|---|---|
| Loss | Numeric only | Numeric + Textual | Textual only |
| Gradient | Score summary (no LLM) | LLM-generated from combined feedback | LLM-generated from textual feedback |
| Optimizer | Top-k trajectory in meta-prompt | Trajectory + gradients + cosine-decay step size | Current instructions + gradients |
| History | `PromptTrajectory` (top-k heap) | `PromptTrajectory` (retrieval-based) | Previous instructions only |

**Codebase files:**
- `PromptMOO/src/prompt_moo/prompt_trajectory.py` — `PromptTrajectory`, `OPROTrajectoryElement`, `GPOTrajectoryElement`
- `PromptMOO/src/prompt_moo/algorithm.py` — `OPRO`, `GPO`, `TextGrad` classes

#### 2.5 Infrastructure Layer (~0.25 pages)

**LLM Workers (Concurry-based):**
- Async worker pools with rate limiting (calls/min, tokens/min) via shared `LimitPool`
- Automatic retries with backoff on API errors
- Provider routing via OpenRouter (DeepInfra, Novita, Groq, etc.)
- Batch invocation with `call_llm_batch` for throughput

**Observability:**
- Every step logged to Parquet (predictions, feedbacks, gradients, prompt updates)
- Run config, error logs, evaluation checkpoints persisted to disk
- Enables post-hoc analysis without re-running experiments

**Codebase files:**
- `PromptMOO/src/prompt_moo/llm_workers.py` — `LLM` worker class
- `PromptMOO/src/prompt_moo/observability.py` — `ObservabilityManager`

#### 2.6 Code Snippet (~0.25 pages)

Include a minimal working example (10-15 lines) showing how to run multi-task prompt optimization:

```python
from prompt_moo import GPO, LLM, Task, Dataset

# Define tasks and algorithm
tasks = [Task(task_name="coherence", ...), Task(task_name="fluency", ...)]
algo = GPO(
    tasks=tasks, steps=20, batch_size=48,
    task_llm=LLM(model_name="llama-3.1-8b-instruct"),
    optimizer_llm=LLM(model_name="llama-3.1-70b-instruct"),
    task_losses={"coherence": "accuracy", "fluency": "accuracy"},
)

# Run optimization
result = algo.train(dataset=SummEvalDataset(), initial_prompt=prompt)
```

**Codebase files:**
- `PromptMOO/expt/Runner-llama3.1.ipynb` — Real experiment configuration cells

### Addressing the "Just API Calls" Problem
Per `_05-system-architecture.qmd`, use these strategies:
1. **Orchestration complexity:** The 4-step loop with per-task decomposition, trajectory management, and multi-LLM coordination.
2. **Composable abstractions:** The Registry pattern enabling any loss/gradient/optimizer to be swapped by string name.
3. **Evaluation infrastructure:** Built-in observability, gradient similarity analysis, experiment grid.
4. **Integration value:** Morphic type system + Concurry async workers + LiteLLM multi-provider routing.

---

## Section 3: Evaluation (~1.0-1.25 pages)

### Goal
Prove that PromptMOO works and produces meaningful results. Show that (a) the framework successfully runs multi-task optimization across algorithms, (b) algorithms exhibit different convergence behaviors, and (c) the gradient conflict analysis provides novel insight into multi-task prompt optimization dynamics.

### Writing Guide References
- **Primary:** `AI-Learning-Gems/Research-Writing/System-Demo-papers/System-Demo-papers/_06-evaluation-and-validation.qmd` — The evaluation spectrum, hybrid approach, and concrete examples from Fabricator/AutoGen Studio/RaLLe/LlamaFactory.
- **Key insight:** "Most strong papers combine two or more strategies." Use controlled experiments + novel analysis.

### Example Papers to Emulate
- **Fabricator** — Controlled experiments comparing generated vs. human data on 5 benchmarks. Quantitative focus.
- **LlamaFactory** — Efficiency experiments (memory, throughput) + downstream task performance across 6 models.
- **RaLLe** — KILT benchmark evaluation + speed analysis.

### Evaluation Strategy: Hybrid (Controlled Experiments + Novel Analysis)

#### 3.1 Experimental Setup (~0.25 pages)

**Datasets (3 multi-task benchmarks):**

| Dataset | Domain | # Tasks | Task Names | Metric Type |
|---|---|---|---|---|
| **SummEval** | Summary evaluation | 4 | coherence, consistency, fluency, relevance | Ordinal (1-5) → accuracy |
| **WildGuard** | Safety evaluation | 3 | prompt_harm, response_harm, response_refusal | Categorical → accuracy |
| **BRIGHTER** | Emotion intensity | 5 | anger, fear, joy, sadness, surprise | Ordinal (0-3) → accuracy |

**Algorithms:** OPRO, GPO, TextGrad (all via PromptMOO)

**LLMs:**
- Task LLM: Llama-3.1-8B-Instruct (the model being prompted)
- Optimizer/Gradient/Loss LLM: Llama-3.1-70B-Instruct (the meta-optimizer)
- Additional: GPT-4.1-nano / GPT-4.1, Qwen3-8B / Qwen3-235B (for cross-model analysis)

**Hyperparameters:** 21 steps, batch_size=48, loss_batch_size=3, gradient_batch_size=4, eval_every=5, 5 replicate runs per configuration.

**Codebase files:**
- `PromptMOO/expt/Runner-llama3.1.ipynb` — Full experiment configuration
- `PromptMOO/src/prompt_moo/data_input.py` — `Dataset` base class

#### 3.2 Experiment 1: Multi-Task Optimization Convergence (~0.35 pages)

**What to show:** Learning curves (accuracy vs. optimization step) for each algorithm on each dataset.

**Expected results (from Analysis notebook):**
- All three algorithms improve over the un-optimized baseline prompt across most tasks.
- Different algorithms converge at different rates and reach different final accuracies.
- Some tasks benefit more from optimization than others (e.g., consistency improves faster than coherence on SummEval).

**Visualization:** 2×2 or 3×4 grid of line plots (mean ± 0.5σ band across 5 replicates), one subplot per (algorithm, metric). Use `hvplot` area plots as in `Analysis.ipynb`.

**Table:** Main results table showing per-task accuracy at step 0 (baseline) and best step for each algorithm. Rows = algorithms, columns = tasks.

**Codebase files:**
- `PromptMOO/expt/Analysis.ipynb` — `compute_stepwise_accuracy()`, `compute_mean_sd_band_per_metric()`, `area_plot_multi_metric()`
- `PromptMOO/src/prompt_moo/analysis.py` — `ExptEvaluator.generate_single_run_df()`

#### 3.3 Experiment 2: Single-Task vs Multi-Task Comparison (~0.25 pages)

**What to show:** Compare multi-task optimization (one prompt for all tasks) vs. single-task optimization (separate prompts per task).

**Expected results:**
- Single-task optimization provides an upper bound per individual task.
- Multi-task optimization may sacrifice per-task accuracy but achieves competitive performance across all tasks simultaneously.
- Some task pairs show synergy (mutual improvement), others show conflict.

**Table:** Rows = {GPO-single, GPO-multi, OPRO-single, OPRO-multi, TextGrad-single, TextGrad-multi}, Columns = per-task accuracy.

**Codebase files:**
- `PromptMOO/expt/Analysis.ipynb` — `discover_algo_runs()` with both `All_Together_B48_L3_G4` (multi-task) and `SingleMetric_SumeEval` (single-task) run IDs.

#### 3.4 Experiment 3: Gradient Conflict Analysis (NOVEL — ~0.25 pages)

**What to show:** This is the most novel analytical contribution. Measure inter-task gradient similarity over the optimization trajectory.

**Method:**
1. Extract per-task textual gradients from each optimization step.
2. Embed gradient texts using `sentence-transformers/all-MiniLM-L6-v2`.
3. Compute pairwise cosine similarity between task gradient embeddings.
4. Plot similarity strength (mean off-diagonal cosine similarity) vs. optimization step.

**Expected results:**
- High gradient similarity = tasks agree on how to improve the prompt (synergy).
- Low gradient similarity = tasks conflict, making multi-objective optimization harder.
- Different algorithms handle gradient conflict differently (GPO may be more robust due to explicit gradient signals).

**Visualization:** Heatmap (task × task cosine similarity) + line plot (similarity strength vs. step) for each algorithm.

**Codebase files:**
- `PromptMOO/expt/Analysis.ipynb` — `load_gradient_texts()`, `compute_similarity_strength()`, `get_cosine_similarity_strength_vector()`

#### 3.5 Prioritization of Experiments (by value)

| Priority | Experiment | Value for Paper | Effort |
|---|---|---|---|
| **P0 (must-have)** | Multi-task convergence (3.2) | Core evidence that the system works | Already done |
| **P0 (must-have)** | Main results table | Quantitative comparison | Already done |
| **P1 (high value)** | Single vs Multi-task (3.3) | Demonstrates the multi-task angle | Partially done |
| **P1 (high value)** | Gradient conflict analysis (3.4) | Novel analysis, differentiator | Analysis code exists |
| **P2 (nice-to-have)** | Cross-model comparison (Llama vs GPT vs Qwen) | Generalizability | Need to run |
| **P2 (nice-to-have)** | Ablation: k, batch_size, step_size | System design validation | Need to run |

---

## Section 4: Related Work (~0.5-0.75 pages)

### Goal
Position PromptMOO against existing tools and approaches. Demonstrate clear differentiation. This is a differentiation exercise, not a literature survey.

### Writing Guide References
- **Primary:** `_03-anatomy-of-a-demo-paper.qmd` — "Related Work in a demo paper serves a different purpose than in a research paper... compare against alternative tools and explain why yours is different."
- **Key pattern:** "Tool X does Y, but does not do Z. Our system addresses Z by..."

### Content Outline

#### 4.1 Single-Task Prompt Optimization Systems

| System | What It Does | What It Lacks |
|---|---|---|
| **DSPy** (Khattab et al., 2023) | Compiles LM programs with MIPRO optimizer | Single-objective only; no multi-task decomposition; framework-specific DSL |
| **TextGrad library** (Yuksekgonul et al., 2024) | PyTorch-like API for textual gradients | Single variable optimization; no multi-task support; no experiment management |
| **OPRO** (Yang et al., 2023) | LLM-as-optimizer with trajectory | Algorithm paper, not a framework; no pluggable components |
| **GPO** (Tang et al., 2024) | Gradient-inspired LLM optimizer | Algorithm paper; no multi-task extension |
| **LangChain** (Chase, 2022) | LLM orchestration framework | No prompt optimization; orchestration only |

**PromptMOO's differentiation:** Unifies all three algorithms under a common API with multi-task support.

#### 4.2 Multi-Objective Prompt Optimization

| System | Method | Limitation |
|---|---|---|
| **MOPO** (COLING 2024) | NSGA-II evolutionary search | Requires 100s of evaluations per generation; no gradient signals |
| **MOPrompt** (2024) | Evolutionary semantic mutations | Same cost issue; discrete search only |
| **EvoPrompt** (2023) | Evolutionary + LLM | Single-objective focus despite evolutionary approach |

**PromptMOO's differentiation:** Extends gradient-based optimizers (cheaper per-step than evolutionary methods) to multi-task setting via per-task decomposition.

#### 4.3 Comparison Table (Figure)

| Feature | PromptMOO | DSPy | TextGrad | MOPO | LangChain |
|---|---|---|---|---|---|
| Multi-task optimization | ✓ | ✗ | ✗ | ✓ | ✗ |
| Gradient-based methods | ✓ (3 algorithms) | ✓ (MIPRO) | ✓ (TextGrad only) | ✗ (evolutionary) | ✗ |
| Unified algorithm comparison | ✓ | ✗ | ✗ | ✗ | ✗ |
| Pluggable components | ✓ (Registry) | Partial | ✗ | ✗ | ✗ |
| Experiment management | ✓ (observability, grid) | ✗ | ✗ | ✗ | ✗ |
| Multi-task gradient analysis | ✓ | ✗ | ✗ | ✗ | ✗ |

### References for This Section
- `AI-Learning-Gems/Prompt-Optimization/Automated Prompt Optimization - From Heuristics to Gradients.md` — Comprehensive taxonomy of all prompt optimization methods
- `AI-Learning-Gems/Prompt-Optimization/Multi-Objective Prompt Optimization for Large Language Models.md` — Multi-objective methods (MOPO, NSGA-II, scalarization)

---

## Section 5: Conclusion (~0.25 pages)

### Goal
Brief summary + future directions. Do not repeat the introduction.

### Content Outline (4-5 sentences)
1. We presented PromptMOO, an open-source framework for multi-task prompt optimization that unifies TextGrad, OPRO, and GPO under a modular 4-step loop.
2. Our experiments on SummEval, WildGuard, and BRIGHTER demonstrate that gradient-based prompt optimization can be effectively extended to the multi-task setting.
3. The gradient conflict analysis reveals that inter-task optimization dynamics vary across algorithms and datasets, providing insights for future algorithm design.
4. Future directions: (a) Pareto-optimal prompt selection using multi-objective optimization theory, (b) integration of evolutionary methods (NSGA-II) as an alternative to gradient-based approaches, (c) scaling to more tasks and larger models, (d) online/adaptive prompt optimization.

### Writing Guide Reference
- `_03-anatomy-of-a-demo-paper.qmd` — "Brief. Summarize the system, its contribution, and state future directions."

---

## Section 6: Limitations + Ethics (~0.5 pages, not counted in page limit)

### Goal
Candid discussion of what the system cannot do. Required since EMNLP 2023.

### Writing Guide References
- `_07-polishing-the-submission.qmd` — "The Limitations Section Done Right" and "Ethics and Broader Impact."

### Limitations Content

1. **API dependency and cost:** PromptMOO relies on external LLM APIs. Each optimization step involves multiple LLM calls (task, loss, gradient, optimizer). A 20-step run on SummEval with batch_size=48 requires ~2,000-4,000 API calls. Cost and latency depend on the provider.

2. **Task metric limitations:** Current evaluation relies on exact-match accuracy for ordinal scales (e.g., predicting 3 vs ground truth 4 is counted as wrong). More nuanced metrics (ordinal correlation, weighted kappa) would better capture partial correctness.

3. **Prompt representation:** The current multi-task template uses independent per-task instructions. It does not model inter-task dependencies or allow shared sub-instructions across tasks.

4. **Scale of evaluation:** Experiments focus on 3-5 tasks per dataset. Scaling to dozens of tasks (as in real production judge systems) is untested.

5. **Gradient conflict resolution:** PromptMOO does not currently implement explicit conflict resolution strategies (e.g., PCGrad, CAGrad from multi-task learning literature). The optimizer LLM implicitly resolves conflicts when given all per-task gradients.

### Ethics Content

1. **LLM output bias:** Prompts optimized by PromptMOO inherit biases from the underlying LLMs. Evaluation prompts that score text quality may reflect biases in the training data of the judge LLM.

2. **Automation of evaluation:** Optimized LLM-as-a-Judge prompts may be used to replace human evaluation. We caution that automated evaluation should complement, not replace, human judgment, especially for subjective or culturally sensitive tasks.

3. **Environmental impact:** The multi-LLM architecture (task + loss + gradient + optimizer LLMs) has a higher computational footprint than single-LLM approaches. We report API call counts to enable cost-aware usage.

4. **License:** PromptMOO will be released under [MIT/Apache-2.0] license.

---

## Demo Video Plan (~2.5 minutes)

### Writing Guide Reference
- `_07-polishing-the-submission.qmd` — "The Demo Video: Your Secret Weapon" with the 4-act structure.

### Video Structure

**Act 1: Setup (20 seconds)**
- `pip install prompt-moo` → Launch Jupyter notebook
- Show the import of PromptMOO components

**Act 2: Core Workflow — Multi-Task Optimization (70 seconds)**
- Show the experiment configuration: define 4 tasks for SummEval, configure GPO algorithm with Llama-3.1 models
- Start the optimization run; show the progress bar
- Narrate: "PromptMOO iteratively optimizes this prompt across four evaluation criteria simultaneously. At each step, it generates predictions, computes per-task losses, generates textual gradients, and updates the prompt."
- Show a step completing with per-task accuracy printout

**Act 3: Differentiating Features (50 seconds)**
- Show the analysis notebook: load completed run, generate learning curves
- Show the 2×2 accuracy plot with mean ± σ bands
- Show the gradient similarity heatmap: "This analysis reveals which tasks agree on how to improve the prompt and which tasks conflict."
- Show the comparison table (single-task vs multi-task)
- Narrate: "PromptMOO's observability layer logs every intermediate artifact, enabling post-hoc analysis without re-running experiments."

**Act 4: Results and Algorithm Comparison (20 seconds)**
- Show final results table across 3 algorithms
- Narrate: "PromptMOO enables fair comparison across TextGrad, OPRO, and GPO on the same multi-task benchmarks, from a single unified codebase."
- End: "PromptMOO is open-source at [URL]."

### Technical Notes
- Record using OBS Studio or QuickTime (1920×1080)
- Audio narration (no background music)
- Upload to YouTube (unlisted) and include link in paper
- Also submit as MPEG4 supplementary material

---

## Appendix Plan (2 pages max)

### Content for Appendix

1. **Full prompt templates** (~0.5 pages): Show the complete `MultiObjectivePromptTemplate` for SummEval with all 4 task instructions, before and after optimization.

2. **Additional experimental results** (~0.5 pages): Per-task accuracy tables for WildGuard and BRIGHTER datasets. Cross-model comparison (Llama vs GPT vs Qwen) if space permits.

3. **Gradient similarity matrices** (~0.5 pages): Full 4×4 heatmaps for each algorithm at different optimization steps (step 0, 10, 20).

4. **Hyperparameter details** (~0.25 pages): Full configuration table (API endpoints, rate limits, retry policies, temperatures, max_tokens).

5. **Dataset statistics** (~0.25 pages): Train/test split sizes, label distributions, example inputs/outputs.

---

## Figures and Tables Summary

| # | Type | Content | Section | Priority |
|---|---|---|---|---|
| 1 | **Figure** | System architecture diagram (4-step loop) | §2 Architecture | P0 |
| 2 | **Figure** | Learning curves (accuracy vs step, mean ± σ bands) | §3 Evaluation | P0 |
| 3 | **Table** | Main results (algorithm × task accuracy) | §3 Evaluation | P0 |
| 4 | **Table** | Comparison with related work | §4 Related Work | P0 |
| 5 | **Figure** | Gradient similarity heatmap | §3 Evaluation | P1 |
| 6 | **Table** | Single-task vs multi-task comparison | §3 Evaluation | P1 |
| 7 | **Code** | Minimal working example (10-15 lines) | §2 Architecture | P0 |
| 8 | **Table** | Algorithm variant comparison (loss/gradient/optimizer) | §2 Architecture | P1 |

---

## Live Demo / Installable Package Plan

**Required by ACL 2026 CFP:** "A link to a live demo website, or a link to a downloadable installation package of the demo must be provided."

### Option A: PyPI Package (Recommended)
- Publish `prompt-moo` to PyPI with `pip install prompt-moo`
- Include a README with quickstart, link to example notebooks
- Provide a Colab notebook that runs a small demo (3 steps, batch_size=4) using a free API key

### Option B: Live Demo (Nice-to-have)
- Gradio Space on HuggingFace showing:
  - Upload a dataset → configure tasks → select algorithm → run optimization → view results
- Use cached results for demo (avoid real-time API costs)

---

## Writing Instructions for the LLM Writing Agent

The following instructions should be followed by any LLM agent tasked with writing the actual paper sections. Write each section independently, referring to the sources listed below.

### General Writing Rules
1. **ACL LaTeX format.** Use the official ACL 2026 style files.
2. **6-page limit.** Every sentence must earn its place. Be concise but precise.
3. **Single-blind.** Include author names, GitHub links, and any adoption metrics directly in the paper.
4. **System contribution.** The contribution is the system, not any individual algorithm. Frame accordingly.
5. **No marketing language.** Describe capabilities factually. Avoid "revolutionary," "groundbreaking," etc.
6. **Consistent naming.** Always use: "PromptMOO" (system name), "TextGrad" / "OPRO" / "GPO" (algorithm names), "Task Predictor" / "Loss Computer" / "Gradient Computer" / "Prompt Optimizer" (component names).

### Source Files Index

#### Research Report on Writing System Demo Papers
Read ALL of these before writing any section:
- `AI-Learning-Gems/Research-Writing/System-Demo-papers/System-Demo-papers/_01-introduction.qmd` — Hook, learning objectives, chapter overview
- `AI-Learning-Gems/Research-Writing/System-Demo-papers/System-Demo-papers/_02-what-is-a-demo-paper.qmd` — Venue rules, review criteria, acceptance rates
- `AI-Learning-Gems/Research-Writing/System-Demo-papers/System-Demo-papers/_03-anatomy-of-a-demo-paper.qmd` — Canonical 6-section structure, page budgets
- `AI-Learning-Gems/Research-Writing/System-Demo-papers/System-Demo-papers/_04-framing-value-proposition.qmd` — Four archetypes, introduction formula, "So What?" test
- `AI-Learning-Gems/Research-Writing/System-Demo-papers/System-Demo-papers/_05-system-architecture.qmd` — Architecture diagrams, code snippets, "Just API Calls" problem
- `AI-Learning-Gems/Research-Writing/System-Demo-papers/System-Demo-papers/_06-evaluation-and-validation.qmd` — Evaluation spectrum, hybrid strategies
- `AI-Learning-Gems/Research-Writing/System-Demo-papers/System-Demo-papers/_07-polishing-the-submission.qmd` — Video, visuals, rejection reasons, checklist
- `AI-Learning-Gems/Research-Writing/System-Demo-papers/System-Demo-papers/_99-closing.qmd` — Key takeaways, template, common mistakes
- `AI-Learning-Gems/Research-Writing/System-Demo-papers/System-Demo-papers/TEXTBOOK-PLAN.md` — Master plan with all source papers indexed

#### Example System Demo Papers (read HTML versions)
- `AI-Learning-Gems/sources/arxiv-2309.09582/paper.html` — Fabricator (EMNLP 2023): exemplary structure
- `AI-Learning-Gems/sources/arxiv-2408.15247/paper.html` — AutoGen Studio (EMNLP 2024): LLM-based tool with design goals
- `AI-Learning-Gems/sources/arxiv-2308.10633/paper.html` — RaLLe (EMNLP 2023): RAG framework with benchmark eval
- `AI-Learning-Gems/sources/arxiv-2403.13372/paper.html` — LlamaFactory (ACL 2024): unified framework with modular components

#### Background on Prompt Optimization
- `AI-Learning-Gems/Prompt-Optimization/Automated Prompt Optimization - From Heuristics to Gradients.md` — Comprehensive chapter covering TextGrad, OPRO, GPO, PEZ, APE, MIPRO, SAMMO, RLPrompt, GrIPS with formal equations and comparative tables
- `AI-Learning-Gems/Prompt-Optimization/Multi-Objective Prompt Optimization for Large Language Models.md` — Multi-objective optimization theory (Pareto optimality, NSGA-II, scalarization, MGDA) applied to prompts

#### Multi-Objective Optimization Background
- `AI-Learning-Gems/Multi-Objective Optimization/1.0. Multi-Task Learning (Deep Learning) as Multi-Objective Optimization.md` — MTL as MOO (Sener & Koltun 2018)
- `AI-Learning-Gems/Multi-Objective Optimization/4. Multi-Objective Optimization in the Era of Large Language Models.md` — MOO for LLMs

#### PromptMOO Codebase
- `PromptMOO/src/prompt_moo/__init__.py` — Public API
- `PromptMOO/src/prompt_moo/algorithm.py` — Core 4-step loop + OPRO/GPO/TextGrad implementations
- `PromptMOO/src/prompt_moo/data_structures.py` — All data types (Task, Batch, PredictionResult, Feedback, TextGradient, etc.)
- `PromptMOO/src/prompt_moo/llm_workers.py` — LLM worker with rate limiting via Concurry
- `PromptMOO/src/prompt_moo/task_predictor.py` — Step 1: Predictions
- `PromptMOO/src/prompt_moo/loss_computer.py` — Step 2: Loss/feedback computation
- `PromptMOO/src/prompt_moo/gradient_computer.py` — Step 3: Text gradient generation
- `PromptMOO/src/prompt_moo/prompt_optimizer.py` — Step 4: Prompt update via meta-prompting
- `PromptMOO/src/prompt_moo/prompt_trajectory.py` — Top-k trajectory tracking
- `PromptMOO/src/prompt_moo/prompt_template_utils.py` — Uni/Multi-objective prompt templates
- `PromptMOO/src/prompt_moo/observability.py` — Run logging and persistence
- `PromptMOO/src/prompt_moo/analysis.py` — Post-hoc metrics and visualization
- `PromptMOO/src/prompt_moo/context_manager.py` — Experiment run discovery
- `PromptMOO/src/prompt_moo/data_input.py` — Dataset abstraction

#### Experiment Notebooks
- `PromptMOO/expt/Runner-llama3.1.ipynb` — Experiment runner (datasets, algorithms, LLM configs, hyperparams)
- `PromptMOO/expt/Analysis.ipynb` — Post-hoc analysis (accuracy curves, gradient similarity, single vs multi-task)

#### KT Sessions and System Diagrams
- `calls/PromptMoo-System-Design-27Sep2025.txt` — System design KT (architecture, components, MOO formulation)
- `calls/PromptMOO Codebase Walkthrough 2025-12-23.md` — Codebase walkthrough (modules, Registry pattern, Concurry)
- `PromptMOO/drafts/System-Demo-paper/system-diagram-parts-ascii.txt` — ASCII system diagram (all components)

#### ACL Requirements
- `PromptMOO/drafts/System-Demo-paper/ACL-System-Demo-requirements.md` — Full ACL 2026 System Demo CFP

---

## Pre-Submission Checklist

Adapted from `_07-polishing-the-submission.qmd`:

### Paper Format
- [ ] Uses official ACL 2026 LaTeX style files
- [ ] Does not exceed 6 pages (excluding references, limitations, ethics)
- [ ] Appendix ≤ 2 pages
- [ ] All text, figures, tables within margins
- [ ] Font sizes in figures legible at print size
- [ ] References complete (no incomplete arxiv entries)

### Content Completeness
- [ ] Introduction with problem → gap → bridge → 4-5 contribution bullets → GitHub link
- [ ] Architecture diagram (single most important figure)
- [ ] At least one code snippet showing minimal working example
- [ ] Algorithm comparison table (OPRO vs GPO vs TextGrad)
- [ ] Evaluation with controlled experiments on 3 datasets
- [ ] Main results table with per-task accuracy
- [ ] Related work with comparison table against DSPy, TextGrad, MOPO, etc.
- [ ] Limitations section (candid, specific)
- [ ] Ethics statement

### Submission Artifacts
- [ ] Demo video (≤2.5 minutes), uploaded with stable link
- [ ] Video link tested from different browser/device
- [ ] GitHub repository is public with README, installation instructions, quickstart
- [ ] PyPI package `pip install prompt-moo` works
- [ ] Colab notebook with minimal demo
- [ ] Live demo URL (if Gradio Space is ready)

### Author Information
- [ ] Author names and affiliations included (single-blind)
- [ ] No concurrent submission to another *CL track
- [ ] OpenReview submission at https://openreview.net/group?id=aclweb.org/ACL/2026/Demo

---

## Execution Timeline

| Date | Milestone |
|---|---|
| Feb 10-14 | Finalize experiments: all datasets × all algorithms × 5 replicates |
| Feb 14-17 | Generate all figures and tables |
| Feb 17-20 | Write full paper draft (all 6 sections) |
| Feb 20-22 | Internal review, iterate on framing and presentation |
| Feb 22-24 | Record demo video, test installation package |
| Feb 24-25 | Camera-ready polish: page budget, figure quality, reference formatting |
| Feb 26 | Final pre-submission checklist pass |
| **Feb 27** | **Submit to OpenReview** |

---
