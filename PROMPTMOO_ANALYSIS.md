# PromptMOO: Full Repository Analysis & Gymnasium Roadmap

---

## 📄 PART 1: What's Done in the Paper

The paper *"PromptMOO: A Framework for Multi-Objective Prompt Optimization with Observable Gradients"* (Parth Darshan & Abhishek Divekar) presents:

### Core Contribution

A **unified framework** that extends single-objective critique-based prompt optimizers (TextGrad, OPRO, GPO) to the **multi-task** setting via per-task loss/gradient decomposition with joint prompt update — without requiring expensive evolutionary search (NSGA-II).

### What the Paper Covers

| Aspect | Detail |
|---|---|
| **Architecture** | 4-step loop: Predict → Loss → Gradient → Optimize |
| **Algorithms** | OPRO, GPO, TextGrad unified under one framework |
| **Multi-task mechanism** | Per-task `NumericFeedback` + `TextGradient` computed independently, then jointly assembled in the optimizer meta-prompt |
| **Datasets** | SummEval (4 ordinal tasks: fluency/coherence/relevance/consistency), WildGuard, BRIGHTER |
| **Metrics** | Accuracy, Macro-F1, Precision, Recall |
| **Novel analysis** | **Gradient conflict analysis** — pairwise cosine similarity of textual gradient embeddings across tasks reveals inter-task optimization conflicts |
| **Key finding** | Fluency collapses after step 60 due to low gradient similarity with other tasks; consistency is most stable |
| **Observability** | Per-step Parquet logging for full reproducibility |
| **Infrastructure** | Concurry worker pools, rate limiting, LiteLLM multi-provider routing |

### Key Paper Results

| Algorithm | Characteristics |
|---|---|
| **OPRO** | Most erratic accuracy curves; relies on scalar-only feedback with no directional signal |
| **TextGrad** | Aggressive updates with high variance; fluency collapses to near-zero between steps 65-80 due to inter-task gradient conflict |
| **GPO** | Most stable consistency accuracy (~0.70); cosine-decay edit schedule constrains update magnitude; fluency still collapses after step 60 |

### Gradient Conflict Analysis (Novel Contribution)

- Extract per-task textual gradients at each step
- Embed using `all-MiniLM-L6-v2`
- Compute pairwise cosine similarity across all task pairs
- **Finding**: Fluency collapse consistent with low gradient similarity between fluency and other tasks
- **Insight**: Task pairs with low gradient similarity may benefit from separate optimization or explicit conflict resolution (e.g., PCGrad)

---

## 🚀 PART 2: Additional Features Implemented Beyond the Paper

The current repository has significant enhancements beyond what's described in the paper.

### 2.1 Algorithm Extensions

| Algorithm | Status | Notes |
|---|---|---|
| **OPRO** | ✅ Paper + Repo | Generate-and-select with top-k trajectory |
| **GPO** | ✅ Paper + Repo | Trajectory + cosine-decay edit distance, embedding-based retrieval |
| **TextGrad** | ✅ Paper + Repo | Textual gradient descent with decomposition modes (S/S/S, S/S/C, S/C/C, C/C/C) |
| **PE2** | ✅ Repo only | Multi-turn conversation-based optimization (Ye et al., ICLR 2024) |
| **GEPA** | 🔄 Draft only | Full implementation in `algorithm/gepa.py` (not finalized) |

Additional GPO features:
- **Hybrid mode** (`use_textual_feedback=True`): adds LLM loss + gradient to GPO (paper found reflection hurts)
- **Trajectory strategies**: `"relevance"` (embedding similarity, paper-faithful) vs `"importance"` (top-k by score, OPRO-style)

### 2.2 Expanded Metrics (12 total, paper used 4)

| Metric | Name | Direction | Range | Description |
|---|---|---|---|---|
| `Accuracy` | `accuracy` | maximize | (0,100) | Exact-match accuracy |
| `F1` | `f1` | maximize | (0,100) | Macro-averaged F1 |
| `Precision` | `precision` | maximize | (0,100) | Macro-averaged precision |
| `Recall` | `recall` | maximize | (0,100) | Macro-averaged recall |
| `MAE` | `mae` | minimize | (0,∞) | Mean absolute error |
| `LCE` | `lce` | minimize | (0,∞) | Log cross-entropy |
| `OffByOne` | `off_by_one` | maximize | (0,100) | Fraction within ±1 |
| `OffByTwo` | `off_by_two` | maximize | (0,100) | Fraction within ±2 |
| `OffByThree` | `off_by_three` | maximize | (0,100) | Fraction within ±3 |
| `Spearman` | `spearman_correlation` | maximize | (-1,1) | Spearman rank correlation |
| `KendallTau` | `kendall_tau` | maximize | (-1,1) | Kendall's tau-b |
| `Pearson` | `pearson_correlation` | maximize | (-1,1) | Pearson r |

### 2.3 Expanded Task Output Specs (5 types)

| Type | Aliases | `num_classes` | Example |
|---|---|---|---|
| `OrdinalIntOutputSpec` | `ordinal_int`, `int` | max-min+1 | `1|2|3|4|5` |
| `OrdinalStrOutputSpec` | `ordinal_str` | len(labels) | `"Low"|"Medium"|"High"` |
| `CategoricalOutputSpec` | `categorical`, `multiclass` | len(labels) | `"Cat"|"Dog"` |
| `BinaryOutputSpec` | `binary` | 2 | `"harmful"|"unharmful"` |
| `FloatRangeOutputSpec` | `float_range`, `float`, `continuous` | 0 | `<-1.0 to 1.0>` |

### 2.4 Advanced Prompt Template

- `MultiObjectivePromptTemplate` stores shared skeleton + per-task instruction dict
- Single-task templates for ablation studies
- Template equation: $\rho = \langle \text{skeleton}, \{\tau_1 \mapsto \iota_1, \ldots, \tau_k \mapsto \iota_k\} \rangle$

### 2.5 Sophisticated Experiment Infrastructure

- **`expt/runner.py`**: ~1100-line orchestration with:
  - LLM factory functions for 4 roles (task/optimizer/gradient/loss)
  - Multiple LLM backends: DeepSeek, Qwen, Claude, GPT-4.1
  - Cost budgets and rate limits per time window
  - `AlgorithmRunner` (concurry Worker) for Ray cluster deployment
  - `resume_failed_runs()` checkpoint recovery
- **`SingleRunContext` + per-algorithm subclasses** (`GPOSingleRunContext`, `OPROSingleRunContext`, `TextGradSingleRunContext`, `EmoPromptSingleRunContext`), built with morphic `SingleRunContext.of(algo_name, run_dir, dataset_config)`: structured experiment directory management

### 2.6 Publication-Quality Plotting Scripts (in `tests/`)

| Script | Type | What It Does |
|---|---|---|
| `plot_textgrad_mode_metrics.py` | **Plotting** | Most sophisticated: mode comparison (SSS/SSC/SCC/CCC/Single) with **Pareto hypervolume indicator** overlays, min/max bands across runs, Panel layout |
| `plot_gradient_specificity.py` | **Plotting** | Bar chart: gradient specificity score per decomposition mode |
| `plot_hparam_metrics.py` | **Plotting** | GPO hparam tuning dashboard (13 configs × 8 metrics) |
| `plot_textgrad_hparam_metrics.py` | **Plotting** | TextGrad hparam tuning: final runs + R1–R10 aggregate comparison |
| `run_mae_runs_1_2.py` | **Runner** | Batch TextGrad val=mae experiments (multi-mode + single-task) |
| `run_mae_runs_2_3.py` | **Runner** | Reproducibility runs 2 & 3 for val=mae experiments |
| `run_nogate_and_singletask.py` | **Runner** | Comprehensive no-gate + single-task ablation (val=none & val=mae) |
| `run_nogate_runs_2_3.py` | **Runner** | Reproducibility runs 2 & 3 for val=none experiments |
| `run_brighter_ssc_mae.py` | **Runner** | Single BRIGHTER SSC+MAE job (rerun of failed job) |

### 2.7 Research Analysis Notebooks

| Notebook | Purpose |
|---|---|
| `Grad_Specificity.ipynb` | Gradient specificity — cosine similarity of gradient embeddings across tasks |
| `RQ3.ipynb` | Feedback adherence scoring — do prompt revisions actually address feedback? |
| `Gradient_Strength.ipynb` | Gradient strength/magnitude comparison across algorithms |
| `RQ.ipynb` | Cross-task gradient similarity analysis |
| `Analysis.ipynb` | Large analysis notebook (~1100 lines) with gradient text extraction and HoloViews visualization |
| `Runner-SingleMetric.ipynb` | Multi-objective vs single-metric ablation studies |
| `Eval_Init_Prompt.ipynb` | Baseline (unoptimized) prompt evaluation |

### 2.8 Additional Infrastructure

| Feature | Location | Notes |
|---|---|---|
| `pymoo`/`moocore` | `requirements.txt`, `tests/plot_textgrad_mode_metrics.py` | Pareto filtering and hypervolume computation |
| Sentence-transformers | GPO algorithm | `mixedbread-ai/mxbai-embed-xsmall-v1` for relevance retrieval |
| Structured output parsing | `task_predictor.py`, `types.py` | JSON extraction with retry + validation |
| `temp_config` | `config.py` | Context manager for reproducible experiments |
| `ObservabilityManager` | `observability.py` | Per-step parquet files + JSONL summary |
| Multi-provider routing | `runner.py` | OpenRouter, DeepInfra, Groq with automatic failover |

### 2.9 Component Architecture Summary

```
src/prompt_moo/
├── __init__.py              # Public API exports
├── config.py                # Global mutable singleton (PromptMOODefaults)
├── types.py                 # Shared types, JSON parsing, LLMPool protocol
├── data_structures.py       # Immutable data classes (Task, Batch, PredictionResult, etc.)
├── data_input.py            # Dataset base class with Registry
├── task_output_spec.py      # 5 output spec types (OrdinalInt, Binary, etc.)
├── task_predictor.py        # Step 1: Generate predictions
├── loss_computer.py         # Step 2: Compute feedback (numeric + textual)
├── gradient_computer.py     # Step 3: Generate textual gradients
├── prompt_optimizer.py      # Step 4: Update prompts
├── prompt_template.py       # Multi-objective prompt templates
├── prompt_trajectory.py     # Heap-based trajectory with embedding retrieval
├── prompt_algorithm.py      # Base class with train() loop
├── metrics.py               # 12 metrics with Registry
├── analysis.py              # LinePlot, HeatmapPlot, ExptEvaluator
├── observability.py         # Per-step parquet logging
├── context_manager.py       # SingleRunContext + per-algo subclasses, morphic of() factory
├── llm_utils.py             # LLM utility functions
├── exceptions.py            # Custom exceptions
└── algorithm/
    ├── __init__.py           # Exports: OPRO, GPO, TextGrad, PE2 + per-algo run contexts
    ├── opro.py               # OPRO algorithm + components
    ├── gpo.py                # GPO algorithm + components
    ├── textgrad.py           # TextGrad algorithm + components
    ├── pe2.py                # PE2 algorithm + components
    └── gepa.py               # GEPA algorithm (draft)
```

---

## 🏋️ PART 3: Gymnasium-Based Multi-Objective Prompt Optimization Roadmap (6–12 Hours)

**Goal**: Wrap the existing PromptMOO pipeline as a **Gymnasium environment** so multi-objective prompt optimization can be treated as a reinforcement learning / environment interaction problem.

**Key Principle**: The heavy lifting is already done — this is **wrapping**, not rebuilding.

### Conceptual Mapping

| Gymnasium Concept | PromptMOO Mapping |
|---|---|
| `env.reset()` | Load dataset, create initial prompt, evaluate baseline (step 0) |
| `env.step(action)` | Run steps 1–4 of the optimization loop once |
| `observation` | Current prompt state (serialized instructions + step number + trajectory summary + per-task metric history) |
| `action` | Instruction update text per task (or selection from candidate pool) |
| `reward` | Per-task metrics vector (accuracy, MAE, etc.) — **multi-objective** |
| `terminated` | Convergence or max steps reached |
| `truncated` | Budget exhausted (API calls, tokens, time) |
| `info` | Full observability dict (gradients, feedbacks, predictions) |
| `env.render()` | Show current prompt + metric dashboard |

---

### 🔴 TIER 1 — Core Gymnasium Environment (3–4 hours)

#### Task 1: `PromptMOOEnv(gym.Env)` — The Main Environment Class
**File**: `src/prompt_moo/env/prompt_moo_env.py`

```python
import gymnasium as gym
from gymnasium import spaces
import numpy as np

class PromptMOOEnv(gym.Env):
    """Gymnasium environment for multi-objective prompt optimization."""

    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(self, dataset, algorithm_name="gpo", max_steps=100,
                 render_mode=None, reward_aggregation="none"):
        super().__init__()
        self.dataset = dataset
        self.algorithm_name = algorithm_name
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.reward_aggregation = reward_aggregation

        # Define spaces
        self.observation_space = spaces.Dict({
            "step": spaces.Discrete(max_steps + 1),
            "metric_history": spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(max_steps + 1, len(dataset.tasks), 12),  # 12 metrics
                dtype=np.float32
            ),
            "instruction_embeddings": spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(len(dataset.tasks), 384),  # embedding dim
                dtype=np.float32
            ),
        })

        # Action: new instruction text per task (string-based)
        # For discrete action space: select from candidate pool
        self.action_space = spaces.Dict({
            task.task_name: spaces.Discrete(num_candidates)
            for task in dataset.tasks
        })

        # Per-task reward vector
        self.reward_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(len(dataset.tasks),),
            dtype=np.float32
        )
```

**Key decisions needed:**
- **Observation encoding**: Embedding vs tokenized vs raw text (embedding recommended for continuous space)
- **Action space**: Discrete (candidate selection) vs Box (continuous embedding → decode to text) vs Text (direct instruction edit)

#### Task 2: Wire `step()` to Existing 4-Step Loop
**File**: `src/prompt_moo/env/prompt_moo_env.py` (continued)

The `step()` method should:
1. Apply the action (update prompt instructions)
2. Call `TaskPredictor.predict()` → predictions
3. Call `LossComputer.compute()` → feedbacks
4. Call `GradientComputer.compute()` → gradients (store in info)
5. Call `PromptOptimizer.optimize()` → new prompt
6. Compute per-task metrics → reward vector
7. Construct observation from updated state

```python
def step(self, action):
    # 1. Apply action to prompt template
    # 2. Run predict → loss → gradient → optimize
    # 3. Compute reward vector from metrics
    # 4. Check termination/truncation
    # 5. Return (observation, reward, terminated, truncated, info)
```

#### Task 3: `reset()` — Dataset Loading, Initial Prompt, Baseline Eval
**File**: `src/prompt_moo/env/prompt_moo_env.py` (continued)

```python
def reset(self, seed=None, options=None):
    super().reset(seed=seed)
    # Load dataset train/test splits
    # Create initial PromptTemplate
    # Evaluate baseline (step 0)
    # Return (observation, info)
```

---

### 🟡 TIER 2 — Multi-Objective Wrapper (1.5–2 hours)

#### Task 4: Reward Aggregation Strategies
**File**: `src/prompt_moo/env/reward_aggregation.py`

| Strategy | Description | When to Use |
|---|---|---|
| **`"none"`** | Return raw reward vector (Dict[str, float]) | Multi-objective RL algorithms (MORL, PCGrad) |
| **`"weighted_sum"`** | $\sum w_i r_i$ | Simple baseline, known task importance |
| **`"chebyshev"`** | $\min_i \max_i w_i (r_i^* - r_i)$ | Sener & Koltun 2018 MTL-as-MOO |
| **`"hypervolume"`** | Hypervolume contribution of this step's reward | Pareto-based optimization |
| **`"tchebycheff_scalarization"`** | Augmented Tchebycheff | Robust Pareto coverage |

#### Task 5: Pareto Hypervolume Tracker
**File**: `src/prompt_moo/env/pareto_tracker.py`

Reuses the `moocore` integration already present in `tests/plot_textgrad_mode_metrics.py`:

```python
from moocore import filter_dominated, hypervolume

class ParetoTracker:
    """Track Pareto front of prompt performance across optimization steps."""

    def __init__(self, ref_point):
        self.ref_point = ref_point
        self.front_points = []  # List of (step, reward_vector) tuples
        self.hypervolumes = []  # Accumulated hypervolume at each step

    def update(self, step, reward_vector):
        self.front_points.append((step, reward_vector))
        dominated = filter_dominated(np.array([p for _, p in self.front_points]))
        hv = hypervolume(dominated, self.ref_point)
        self.hypervolumes.append(hv)

    def get_hypervolume_history(self):
        return self.hypervolumes
```

---

### 🟢 TIER 3 — Integration & Plotting Scripts (1.5–2 hours)

#### Task 6: Benchmark Runner Script
**File**: `tests/run_gym_benchmark.py`

Follow the pattern of existing `run_mae_runs_1_2.py`:
- Run gymnasium-based optimization across datasets × algorithms
- Record per-step metrics to parquet
- Print delta tables (step 0 → final)

```python
# Similar structure to run_mae_runs_1_2.py:
# 1. Import PromptMOOEnv
# 2. Create env for each dataset/algorithm combo
# 3. Run optimization loop (random agent, greedy agent, gradient-based agent)
# 4. Save results to tests/e2e_outputs/unified/gym_*/
# 5. Print comparison delta tables
```

#### Task 7: Plotting Script for Gymnasium Runs
**File**: `tests/plot_gym_metrics.py`

Extend the pattern from `plot_textgrad_mode_metrics.py`:
- Reward curves per task over optimization steps
- Pareto front evolution (2D/3D scatter at selected steps)
- Hypervolume progression over steps
- Action distribution histograms (what kind of instructions are selected)
- Comparison: gymnasium-based vs original `train()` loop

```python
# Reuse existing patterns:
# - hvplot for line/scatter plots
# - moocore for Pareto/hypervolume
# - Panel for layout composition
# - Bokeh for interactive HTML output
```

#### Task 8: Environment Wrappers
**File**: `src/prompt_moo/env/wrappers.py`

```python
class SingleObjectiveWrapper(gym.Wrapper):
    """Scalarize multi-objective reward for standard RL algorithms."""
    def __init__(self, env, weights):
        super().__init__(env)
        self.weights = weights
        # Override reward_space to Box(shape=(1,))

class RewardNormalizer(gym.Wrapper):
    """Normalize per-task reward scales to [0, 1]."""
    def __init__(self, env):
        super().__init__(env)
        self.reward_mins = None
        self.reward_maxs = None

class ParetoQWrapper(gym.Wrapper):
    """Maintain per-objective Q-values for MORL."""
    # For multi-objective Q-learning approaches
```

---

### 🔵 TIER 4 — Polish & Documentation (1–2 hours)

#### Task 9: Example Notebook
**File**: `expt/PromptMOO-Gymnasium.ipynb`

```
Cell 1: Setup paths + imports
Cell 2: Load dataset (SummEval)
Cell 3: Create PromptMOOEnv
Cell 4: Run random agent (baseline)
Cell 5: Run greedy metric-improvement agent
Cell 6: Run gradient-based agent (using existing TextGrad components)
Cell 7: Compare reward curves
Cell 8: Plot Pareto fronts
Cell 9: Hypervolume comparison table
```

#### Task 10: Config Extension + Tests
**File**: `src/prompt_moo/config.py` — add gymnasium-specific defaults

```python
# Add to PromptMOODefaults:
max_episode_steps: int = 100
reward_aggregation: str = "none"
observation_encoding: str = "embedding"  # "embedding" | "tokenized" | "raw"
embedding_model_name: str = "mixedbread-ai/mxbai-embed-xsmall-v1"
```

**File**: `tests/test_gym_env.py`

```python
class TestPromptMOOEnv:
    def test_reset_returns_valid_observation(self): ...
    def test_step_returns_correct_types(self): ...
    def test_reward_shape_matches_tasks(self): ...
    def test_termination_at_max_steps(self): ...
    def test_truncation_on_budget_exhaustion(self): ...
    def test_observation_space_contains(self): ...
    def test_single_objective_wrapper(self): ...
    def test_pareto_tracker_hypervolume(self): ...
```

---

### 📋 Implementation Checklist (Ordered by Priority)

| # | Task | Est. Time | Tier | Status |
|---|---|---|---|---|
| 1 | `PromptMOOEnv(gym.Env)` — obs/action/reward spaces | 2h | 🔴 Core | ❌ |
| 2 | Wire `step()` to existing 4-step loop components | 1.5h | 🔴 Core | ❌ |
| 3 | `reset()` — dataset loading, initial prompt, baseline eval | 0.5h | 🔴 Core | ❌ |
| 4 | Reward aggregation strategies (scalarize/Chebyshev/Pareto) | 1.5h | 🟡 MOO | ❌ |
| 5 | Pareto hypervolume tracker (reuse `moocore`) | 1h | 🟡 MOO | ❌ |
| 6 | Benchmark runner script (`tests/run_gym_benchmark.py`) | 1h | 🟢 Scripts | ❌ |
| 7 | Plotting script (`tests/plot_gym_metrics.py`) | 1.5h | 🟢 Scripts | ❌ |
| 8 | Env wrappers (single-obj, reward normalizer) | 1h | 🟢 Scripts | ❌ |
| 9 | Example notebook | 1h | 🔵 Polish | ❌ |
| 10 | Config extension + tests | 1h | 🔵 Polish | ❌ |
| | **TOTAL** | **~12h** | | |

---

### 🔑 Key Reusable Assets

The heavy lifting is already done — you're **wrapping**, not rebuilding:

| Asset | Location | What It Provides |
|---|---|---|
| **4-step loop** | `prompt_algorithm.py` → `train()` | Full optimization loop with hooks |
| **All components** | `task_predictor.py`, `loss_computer.py`, `gradient_computer.py`, `prompt_optimizer.py` | Registry-lookupable, pluggable |
| **Pareto/hypervolume** | `tests/plot_textgrad_mode_metrics.py` | `moocore.filter_dominated`, `moocore.hypervolume` |
| **12 metrics** | `metrics.py` | Direction-aware, normalized scores |
| **Observability** | `observability.py` | Per-step parquet logging |
| **Experiment infra** | `runner.py`, `context_manager.py` (`SingleRunContext.of`) | Ray deployment, checkpoint recovery |
| **Sentence-transformers** | GPO algorithm | Embedding-based retrieval for observations |
| **Config system** | `config.py` | `temp_config` context manager |

---

### 🏗️ Recommended File Structure (New Files)

```
src/prompt_moo/
└── env/
    ├── __init__.py              # gymnasium.register("PromptMOO-v0")
    ├── prompt_moo_env.py        # PromptMOOEnv(gym.Env)
    ├── reward_aggregation.py    # Scalarize/Chebyshev/Pareto strategies
    ├── pareto_tracker.py        # Pareto front + hypervolume tracking
    └── wrappers.py              # SingleObjectiveWrapper, RewardNormalizer

tests/
├── test_gym_env.py              # Unit tests for environment
├── run_gym_benchmark.py         # Benchmark runner script
└── plot_gym_metrics.py          # Publication-quality plotting

expt/
└── PromptMOO-Gymnasium.ipynb    # End-to-end example notebook
```

---

*Generated: 2026-07-08 | Repository: [ARDivekar/PromptMOO](https://github.com/ARDivekar/PromptMOO)*
