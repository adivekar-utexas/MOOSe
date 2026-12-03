"""EmoPrompt population member: data container for multi-objective
evolutionary prompt optimization.

Implements the population-member structure used by EmoPrompt
(Baumann & Kramer, "Evolutionary Multi-Objective Optimization of Large
Language Model Prompts for Balancing Sentiments", EvoApplications 2024,
doi:10.1007/978-3-031-56855-8_13).  Where EvoPromptPopulationMember
caches only per-objective metric scores, an EmoPrompt member additionally
caches the **per-sample predictions** of its evaluation so later
evolutionary operators (selection, crossover, mutation) can inspect exactly
what the member predicted on the training sample without re-querying the
task LLM.

Module contents:
    EmoPromptPopulationMember — prompt candidate + per-sample predictions +
        task-wise fitness metrics.
    EmoPromptChildSpec — parent-selection outcome for one child, a plain
        dict ("prompts" + "decision").
    EmoPromptSampler — pure parent/child sampling: draws 2 parent prompts
        per child and returns the mutate/combine decision (no population
        math).
    EmoPromptState — NSGA-II computation + bookkeeping: Pareto fronts,
        ranks, crowding distances, hypervolume, and survivor selection;
        created once per run and driven per step (sample_children →
        advance) by EmoPrompt, which owns the loop length.
    EmoPromptOptimizer — LLM operators for a child spec: mutation of one
        parent, or crossover of two followed by mutation.
    EmoPrompt — the algorithm class (custom NSGA-II train loop).  Its
        observability ledger is written per step as
        ``run_logs/step_NNNN.parquet`` holding one row per generated
        child prompt (``child_index`` = 1-based generation index),
        each row carrying the step-level page plus that child's
        lineage: decision (mutate/combine), parent ids and prompts,
        the mutation prompt index, the crossover call (combine only),
        fitness, and survival after environmental selection.
"""

import json
import os
import random as _random
import time
import traceback
import warnings
from datetime import datetime
from typing import (
    Any,
    ClassVar,
    Dict,
    List,
    Optional,
    Union,
    Set,
    Tuple,
    TypedDict,
)

import numpy as np
import pandas as pd
from concurry import ProgressBar
from morphic import Typed, validate
from morphic.typed import format_exception_msg
from pydantic import Field, PrivateAttr
from pymoo.indicators.hv import HV

from ..config import promptmoo_config
from ..context_manager import SingleRunContext
from ..data_input import Dataset
from ..data_structures import (
    Batch,
    DatasetSample,
    NumericFeedback,
    OptimizerResult,
    PredictionResult,
    Task,
    TaskInstruction,
    TextGradient,
    TextualFeedback,
)
from ..instruction_schema import (
    parse_structured_instructions,
    render_current_instructions,
    render_output_schema,
)
from ..loss_computer import LossComputer
from ..metrics import Metric
from ..observability import ObservabilityManager
from ..prompt_algorithm import PromptAlgorithm
from ..prompt_optimizer import PromptOptimizer
from ..types import AggregationMode, EmoChildDecision, EmoSamplerStrategy
from ..prompt_template import PromptTemplate
from ..prompt_trajectory import PromptTrajectory
from ..prompt_artifacts import (FINAL_FRONT, PARETO_FRONT_FILE, dump_yaml, load_yaml, prompt_artifact_path,
                                read_saved_prompt)
from ..resume import ResumePoint, plain
from ..runtime_config import DatasetConfig, LLMConfig
from ..task_predictor import TaskPredictor, resolve_task_predictor_name

__all__ = [
    "EmoPromptPopulationMember",
    "EmoPromptChildSpec",
    "EmoPromptSampler",
    "EmoPromptState",
    "EmoPromptOptimizer",
    "EmoPrompt",
    "EmoPromptSingleRunContext",
]


class EmoPromptPopulationMember(Typed):
    """A single member of the EmoPrompt evolutionary population.

    Each member bundles everything the EmoPrompt evolutionary operators
    need about one prompt candidate:

    1. **Prompt** — the full PromptTemplate (frozen skeleton +
       per-task instructions).  The instruction for each task lives in
       prompt_template.instruction (a {task_name: instruction}
       dict); use the :attr:`instructions` property for a plain copy.
       Members are immutable Typed models, so evolving a prompt means
       building a new member with a new template rather than mutating.

    2. **Predictions** — :attr:`predictions`, a List[Dict] with one
       entry per training sample::

           {"sample_id": <str>, "task_outputs": {task_name: prediction, ...}}

       (plus "parser_error" when parsing of that sample's LLM response
       failed).  Built from PredictionResult lists via
       :meth:`predictions_from_results`.  Cached so evolutionary operators
       can inspect a member's behaviour without re-querying the task LLM.

    3. **Task-wise fitness metrics** — :attr:`performance_list`, one
       Metric instance per task (e.g. Accuracy, F1, MAE)
       in the same order as prompt_template.tasks.  The scalar
       :attr:`fitness_score` aggregates them as the mean of
       Metric.normalized_score (higher is always better, regardless of
       each metric's optimization_direction); the per-task metrics are
       preserved for multi-objective selection.

    Attributes:
        member_id: Run-unique identifier (drawn from a monotonic
            counter at creation; never reused across the run).
        prompt_template: The full prompt (skeleton + per-task instructions).
        predictions: Per-sample prediction dicts (one per training sample).
        performance_list: Task-wise fitness Metric instances cached
            after evaluation.
        metadata: Optional arbitrary key-value data (e.g. step, parent ids).

    Private attrs
    -------------
    _fitness_score:
        The aggregate fitness (average of Metric.normalized_score
        across performance_list).  Higher is always better.
        Computed automatically by post_initialize.
    """

    # ------------------------------------------------------------------
    # Fields
    # ------------------------------------------------------------------

    member_id: int
    prompt_template: Any  # PromptTemplate — string annotation avoids circular import
    predictions: List[Dict[str, Any]] = Field(default_factory=list)
    performance_list: List[Any] = Field(default_factory=list)  # List[Metric]
    metadata: Dict[str, Any] = Field(default_factory=dict)

    _fitness_score: float = PrivateAttr(default=0.0)

    # ------------------------------------------------------------------
    # Init hooks
    # ------------------------------------------------------------------

    @classmethod
    def pre_initialize(cls, data: dict) -> None:
        """Pre-init hook (no longer mutates data).

        _fitness_score is a PrivateAttr and must NOT appear in the
        data dict passed to __init__ (the model is extra="forbid").
        It is computed after construction in :meth:`post_initialize`.
        """
        return

    def post_initialize(self) -> None:
        """Compute _fitness_score from performance_list.

        Averages metric.normalized_score across all entries.  A
        missing or empty performance_list yields a fitness of 0.0.
        Uses object.__setattr__ to bypass the frozen model when
        writing the private attribute.
        """
        perf = self.performance_list or []
        if len(perf) > 0:
            score: float = sum(
                m.normalized_score for m in perf
            ) / len(perf)
        else:
            score = 0.0
        object.__setattr__(self, "_fitness_score", score)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def fitness_score(self) -> float:
        """Aggregate fitness (average of Metric.normalized_score).

        Higher is always better — normalized_score is already oriented
        regardless of the metric's optimization_direction.
        """
        return self._fitness_score

    @property
    def instructions(self) -> Dict[str, Dict[str, Any]]:
        """JSON-ready accessor: {task_name: {instructions, criteria}} from the template."""
        return {name: value.model_dump() for name, value in self.prompt_template.instruction.items()}

    @property
    def n_objectives(self) -> int:
        """Number of cached task-wise fitness metrics."""
        return len(self.performance_list)

    @property
    def n_predictions(self) -> int:
        """Number of cached per-sample prediction entries."""
        return len(self.predictions)

    @property
    def task_metric_values(self) -> Dict[str, Optional[float]]:
        """{task_name: raw fitness value} for every task in the template.

        Tasks without a cached metric map to None.
        """
        return {
            task.task_name: self.get_task_fitness(task.task_name)
            for task in self.prompt_template.tasks
        }

    # ------------------------------------------------------------------
    # Task-wise accessors
    # ------------------------------------------------------------------

    def get_task_metric(self, task_name: str) -> Optional[Any]:
        """Return the fitness Metric cached for *task_name*.

        The cache is positional: performance_list[i] corresponds to
        prompt_template.tasks[i] (the algorithm builds
        performance_list by iterating its task list, which matches the
        template's task order).

        Args:
            task_name: Name of the task to look up.

        Returns:
            The Metric instance for the task, or None when the task
            is not part of the template or no metric was cached for it.
        """
        task_order: List[str] = [t.task_name for t in self.prompt_template.tasks]
        if task_name not in task_order:
            return None
        idx: int = task_order.index(task_name)
        if idx >= len(self.performance_list):
            return None
        return self.performance_list[idx]

    def get_task_fitness(self, task_name: str) -> Optional[float]:
        """Raw value of the fitness metric cached for *task_name*.

        Args:
            task_name: Name of the task to look up.

        Returns:
            The metric's raw value (e.g. accuracy in [0, 1], MAE in
            [0, inf) — orientation-agnostic), or None when no
            metric is cached for the task.
        """
        metric = self.get_task_metric(task_name)
        if metric is None:
            return None
        return float(metric.value)

    # ------------------------------------------------------------------
    # Prediction-format helpers
    # ------------------------------------------------------------------

    @staticmethod
    def predictions_from_results(
        prediction_results: List[PredictionResult],
    ) -> List[Dict[str, Any]]:
        """Convert PredictionResult objects into the predictions format.

        Each PredictionResult becomes one dict::

            {
                "sample_id": <str>,
                "task_outputs": {task_name: predicted_value, ...},
                # included only when parsing of the response failed:
                "parser_error": <str>,
            }

        Args:
            prediction_results: Results returned by TaskPredictor.predict
                for one evaluation pass over the training sample.

        Returns:
            List of per-sample prediction dicts (same order as the input).
        """
        entries: List[Dict[str, Any]] = []
        for result in prediction_results:
            entry: Dict[str, Any] = {
                "sample_id": result.sample_id,
                "task_outputs": dict(result.task_outputs),
                "prompt": result.prompt,
                "raw_response": result.raw_response,
            }
            if result.parser_error is not None:
                entry["parser_error"] = result.parser_error
            entries.append(entry)
        return entries

    def __repr__(self) -> str:
        return (
            f"EmoPromptPopulationMember(id={self.member_id}, "
            f"fitness={self._fitness_score:.4f}, "
            f"n_objectives={self.n_objectives}, "
            f"n_predictions={self.n_predictions})"
        )


# ---------------------------------------------------------------------------
# EmoPrompt child-generation spec (plain dict)
# ---------------------------------------------------------------------------


class EmoPromptChildSpec(TypedDict):
    """Parent-selection outcome for generating one EmoPrompt child.

    A plain dict with exactly three keys:

    - "prompts" — the sampled parent PromptTemplate(s): **1**
      prompt when "decision" is "mutate", **2** when it is
      "combine".
    - "decision" — "mutate" (single parent: the binary-tournament
      winner, mutated) or "combine" (both parents are crossed over and
      the result is mutated).
    - "parent_ids" — the run-unique member ids of the sampled
      parents, in the same order as "prompts" (1 id for "mutate",
      2 for "combine").  Carried so the child's lineage (which
      members it descended from, and via which operator) can be
      logged.
    """

    prompts: List[PromptTemplate]
    decision: EmoChildDecision
    parent_ids: List[int]


#: The paper's mutation prompts (paper.tex:174-176), adapted to the structured
#: JSON contract the same way as the crossover prompt: "1-sentence instruction
#: to generate text" becomes "a concise instruction and a one-line description
#: per label".  #3 has no such constraint and is verbatim.
MUTATION_PROMPTS: Dict[int, str] = {
    1: ("Change this prompt, but it should still be a concise instruction and a one-line "
        "description per label:"),
    2: "Modify this prompt to generate a concise instruction and a one-line description per label:",
    3: "Generate a variation of the following prompt while keeping the semantic meaning:",
}
#: Mutation prompt used on the mutate path (one parent, no crossover).
DEFAULT_MUTATION_PROMPT_INDEX: int = 3


class EmoPromptChildResult(OptimizerResult):
    """One generated child: the final mutation call plus its crossover call (combine path).

    ``new_prompt``/``meta_prompt``/``raw_response`` describe the mutation
    call that produced the child.  ``crossover`` is the crossover call whose
    output was mutated, or ``None`` on the mutate path.
    """

    crossover: Optional[OptimizerResult] = None
    mutation_prompt_index: int = DEFAULT_MUTATION_PROMPT_INDEX


# ---------------------------------------------------------------------------
# Pareto helpers (all objectives maximized)
# ---------------------------------------------------------------------------


def _objective_matrix(
    population: List[EmoPromptPopulationMember],
) -> Tuple[List[int], np.ndarray]:
    """Objective matrix from members' cached fitness metrics.

    Row *j* of the returned matrix is the Metric.normalized_score
    vector (higher is always better) of population[metric_indices[j]].
    Members without cached metrics are skipped.

    Returns:
        (metric_indices, X) where X has shape
        (n_metric_members, n_objectives) and is empty when no member
        has cached metrics.

    Raises:
        ValueError: If members cache different numbers of metrics.
    """
    indices: List[int] = []
    rows: List[List[float]] = []
    for i, member in enumerate(population):
        perf = member.performance_list or []
        if len(perf) == 0:
            continue
        indices.append(i)
        rows.append([float(p.normalized_score) for p in perf])
    if len(rows) == 0:
        return indices, np.zeros((0, 0))
    lengths = {len(r) for r in rows}
    if len(lengths) > 1:
        raise ValueError(
            "EmoPrompt: inconsistent number of objectives across "
            f"population members: {sorted(lengths)}.  Every member must "
            "cache the same number of task-wise fitness metrics."
        )
    return indices, np.array(rows, dtype=float)


def _dominates(a: np.ndarray, b: np.ndarray) -> bool:
    """True if *a* Pareto-dominates *b* (all objectives maximized)."""
    return bool(np.all(a >= b) and np.any(a > b))


def _non_dominated_fronts(X: np.ndarray) -> List[List[int]]:
    """Non-dominated sort of *X* (rows, all objectives maximized).

    Rank-by-rank elimination: a full N² comparison checks every prompt
    against every other prompt in the pool; a prompt is non-dominated
    when no other prompt dominates it (i.e. no other prompt is at least
    as good on every metric and strictly better on at least one).  The
    non-dominated prompts form the rank-0 Pareto front.  They are then
    eliminated from the pool and the N² comparison repeats on the
    leftovers for rank 1, and so on until the pool is empty.

    Returns:
        List of fronts; each front is a list of row indices, ordered from
        the Pareto front (rank 0) down to the most-dominated members.
    """
    remaining: List[int] = list(range(X.shape[0]))
    fronts: List[List[int]] = []
    while remaining:
        front: List[int] = []
        leftovers: List[int] = []
        for i in remaining:
            dominated: bool = any(
                _dominates(X[j], X[i])
                for j in remaining
                if j != i
            )
            if dominated:
                leftovers.append(i)
            else:
                front.append(i)
        fronts.append(front)
        remaining = leftovers
    return fronts


def _crowding_distance_by_front(
    X: np.ndarray,
    fronts: List[List[int]],
) -> List[float]:
    """NSGA-II crowding distance of each row of *X*, computed per front.

    Shared by :meth:`EmoPromptState.crowding_distances` and
    :meth:`EmoPromptState.calc_crowding_distance` so the formula cannot
    drift apart.  For each front and each objective: sort the front's
    rows on that objective, assign inf to the two boundary rows, and
    give interior row *i* the neighbor distance
    (next - prev) / (max - min); the crowding distance is the sum
    over objectives.  The formula is direction-agnostic, so it applies
    unchanged to maximized objectives.  A single-row front gets inf
    (both boundary slots fall on the same row).

    Defensive divergence from the reference: when a front's objective
    span is zero, interior rows get 0.0 instead of nan.  Rows
    not listed in any front get 0.0.

    Args:
        X: Objective matrix (rows = members, columns = objectives).
        fronts: Non-dominated fronts as lists of row indices into *X*
            (e.g. from :func:`_non_dominated_fronts`).

    Returns:
        Crowding distance per row of *X* (position-aligned).
    """
    n: int = X.shape[0]
    crowding: List[float] = [0.0] * n
    if n == 0:
        return crowding
    n_obj: int = X.shape[1]
    for front in fronts:
        rows: List[int] = [i for i in front if 0 <= i < n]
        if len(rows) == 0:
            continue
        costs: np.ndarray = X[rows]
        size: int = costs.shape[0]
        d: np.ndarray = np.zeros((size, n_obj))
        for j in range(n_obj):
            order: np.ndarray = np.argsort(costs[:, j])
            d[order[0], j] = np.inf
            d[order[-1], j] = np.inf
            span: float = float(costs[order[-1], j] - costs[order[0], j])
            for local_i in range(1, size - 1):
                if span == 0.0:
                    d[order[local_i], j] = 0.0
                    continue
                d[order[local_i], j] = (
                    costs[order[local_i + 1], j]
                    - costs[order[local_i - 1], j]
                ) / span
        for local_i in range(size):
            crowding[rows[local_i]] = float(d[local_i, :].sum())
    return crowding


# ---------------------------------------------------------------------------
# EmoPrompt Sampler (NSGA-II configuration)
# ---------------------------------------------------------------------------


class EmoPromptSampler(Typed):
    """Parent/child sampling for EmoPrompt (NSGA-II child generation).

    Stateless, like EvoPromptSampler — carries **no population** and
    does **no population math**.  Crowding distances, hypervolume, and
    survivor selection live on :class:`EmoPromptState`, which drives this
    sampler by passing in the precomputed crowding distances.

    Two strategies are defined following the EmoPrompt paper
    (Baumann & Kramer, 2024).  **Only "nsga2" is implemented**;
    "moead" raises NotImplementedError.

    **Child generation** (:meth:`sample_children`) — at each step,
    num_children child specs are produced.  For each child:

    1. Draw 2 distinct parents uniformly at random from the population.
    2. With probability p_mutate take the **mutation** path: keep the
       winner of the NSGA-II binary tournament between the 2 parents —
       lower rank first, then higher crowding distance, then uniform
       random on an exact tie (ranks and crowding computed by
       :meth:`EmoPromptState.tournament_info` and passed in by the
       caller) — and discard the other.  The result is
       {"prompts": [winner_prompt], "decision": "mutate"}.
    3. With probability p_combine = 1 - p_mutate take the **combine**
       path: keep both parents; the optimizer LLM crosses them over and
       then mutates the crossover result.  The result is
       {"prompts": [prompt_1, prompt_2], "decision": "combine"}.

    Attributes:
        strategy: "nsga2" (implemented) or "moead" (not yet).
        p_mutate: Probability of the mutation path for each child.
            p_combine = 1 - p_mutate.
    """

    strategy: EmoSamplerStrategy = EmoSamplerStrategy.NSGA2
    p_mutate: float = Field(default=0.5, ge=0.0, le=1.0)

    @property
    def p_combine(self) -> float:
        """Probability of the combine path (1 - p_mutate)."""
        return 1.0 - self.p_mutate

    def _check_strategy(self) -> None:
        """Raise unless the implemented "nsga2" strategy is selected."""
        if self.strategy != EmoSamplerStrategy.NSGA2:
            raise NotImplementedError(
                f"EmoPromptSampler: strategy={self.strategy!r} is not "
                f"implemented yet; only 'nsga2' is supported."
            )

    # ------------------------------------------------------------------
    # Parent sampling (child generation)
    # ------------------------------------------------------------------

    def sample_parents(
        self,
        population: List[EmoPromptPopulationMember],
        n: int = 2,
    ) -> List[EmoPromptPopulationMember]:
        """Draw *n* distinct parents uniformly at random.

        Args:
            population: Current population.
            n: Number of parents to draw.

        Returns:
            List of *n* distinct EmoPromptPopulationMember instances.

        Raises:
            ValueError: If the population has fewer than *n* members.
        """
        self._check_strategy()
        if len(population) < n:
            raise ValueError(
                f"EmoPromptSampler.sample_parents: need {n} parents but "
                f"population has only {len(population)} member(s)."
            )
        indices: List[int] = _random.sample(range(len(population)), n)
        return [population[i] for i in indices]

    def sample_for_child(
        self,
        population: List[EmoPromptPopulationMember],
        ranks: List[int],
        crowding: List[float],
    ) -> EmoPromptChildSpec:
        """Sample the 2 parents for one child and decide mutate vs combine.

        Draws 2 distinct parents uniformly at random:

        - **Mutate** (probability :attr:`p_mutate`): the winner of the
          NSGA-II binary tournament between the 2 parents survives —
          lower rank first, higher crowding distance on equal ranks,
          uniform random on an exact tie — one prompt is returned.
        - **Combine** (probability :attr:`p_combine`): both parents'
          prompts are returned.

        Args:
            population: Current population.
            ranks: Per-member front ranks, position-aligned with
                *population* (e.g. from
                :meth:`EmoPromptState.tournament_info`).
            crowding: Per-member crowding distances, position-aligned
                with *population*.

        Returns:
            {"prompts": [PromptTemplate], "decision": "mutate",
            "parent_ids": [winner_member_id]} or
            {"prompts": [PromptTemplate, PromptTemplate], "decision":
            "combine", "parent_ids": [parent_1_id, parent_2_id]}.

        Raises:
            ValueError: If the population has fewer than 2 members.
        """
        self._check_strategy()
        return self._sample_for_child(population, ranks, crowding)

    def sample_children(
        self,
        population: List[EmoPromptPopulationMember],
        num_children: int,
        ranks: List[int],
        crowding: List[float],
    ) -> List[EmoPromptChildSpec]:
        """Sample num_children child specs (one dict per child).

        The caller (typically :meth:`EmoPromptState.sample_children`)
        computes the ranks and crowding distances once and passes them
        in, so sampling *k* children costs one tournament-info pass
        plus *k* draws.

        Raises:
            ValueError: If the population has fewer than 2 members.
        """
        self._check_strategy()
        return [
            self._sample_for_child(population, ranks, crowding)
            for _ in range(num_children)
        ]

    @staticmethod
    def _better_parent(
        i: int,
        j: int,
        ranks: List[int],
        crowding: List[float],
    ) -> int:
        """NSGA-II binary tournament between members *i* and *j*.

        Lower front rank wins; on equal ranks the higher crowding
        distance wins; on an exact tie the winner is chosen uniformly
        at random (the reference better_parent tournament).  The
        rank-first comparison is the NSGA-II sampling metric — the
        sampler currently only implements "nsga2" (guarded by
        _check_strategy).
        """
        if ranks[i] != ranks[j]:
            return i if ranks[i] < ranks[j] else j
        if crowding[i] != crowding[j]:
            return i if crowding[i] > crowding[j] else j
        return _random.choice([i, j])

    def _sample_for_child(
        self,
        population: List[EmoPromptPopulationMember],
        ranks: List[int],
        crowding: List[float],
    ) -> EmoPromptChildSpec:
        """Core per-child parent-selection step (shared by both entry points).

        The caller computes the ranks and crowding distances once per
        call and passes them in; this method only performs the parent
        draw and the mutate/combine decision.  See
        :meth:`sample_children` for the paper-level description of the
        two paths.
        """
        if len(population) < 2:
            raise ValueError(
                f"EmoPromptSampler: need 2 parents but population has only "
                f"{len(population)} member(s)."
            )

        # 1. PARENT SELECTION — draw the 2 candidate parents uniformly at
        #    random from the population.  Every member has an equal chance
        #    of being drawn, regardless of rank, front, or crowding
        #    distance (rank and distance matter only in step 2 below).
        indices: List[int] = _random.sample(range(len(population)), 2)

        # 2. OPERATOR DECISION — this is the random coin flip that decides
        #    which evolutionary operator generates THIS child: with
        #    probability p_mutate the child is a **mutation** of a
        #    single parent, otherwise (probability p_combine) it is a
        #    **combination** of both parents.
        if _random.random() < self.p_mutate:
            # MUTATE path — only ONE of the 2 sampled parents survives.
            # The winner is decided by the NSGA-II binary tournament
            # (_better_parent): lower front rank wins; crowding
            # distance is compared ONLY on equal ranks (the NSGA-II
            # sampling metric); an exact tie falls back to uniform random.
            winner: int = self._better_parent(
                indices[0], indices[1], ranks, crowding,
            )
            return EmoPromptChildSpec(
                prompts=[population[winner].prompt_template],
                decision=EmoChildDecision.MUTATE,
                parent_ids=[population[winner].member_id],
            )

        # COMBINE path — keep BOTH sampled parents so the optimizer LLM
        # can combine their prompt-instructions into one new prompt.
        return EmoPromptChildSpec(
            prompts=[population[i].prompt_template for i in indices],
            decision=EmoChildDecision.COMBINE,
            parent_ids=[population[i].member_id for i in indices],
        )


# ---------------------------------------------------------------------------
# EmoPrompt state (NSGA-II bookkeeping)
# ---------------------------------------------------------------------------


class EmoPromptState(Typed):
    """Maintains the state of the NSGA-II algorithm for EmoPrompt.

    Direct analogue of the numeric NSGA2 reference implementation: the
    population of EmoPromptPopulationMember replaces the
    {'position', 'cost', 'rank', 'crowding_distance'} individuals, and
    the state carries exactly the bookkeeping the reference loop mutates —
    current population, Pareto fronts (F), ranks, crowding distances,
    and the iteration counter.  The reference's numerical
    crossover/mutation operators are replaced by LLM prompt generation
    driven by the co-located :attr:`sampler`.

    All objectives are **maximized** (Metric.normalized_score), so
    dominance is >=/> — the mirror image of the reference's
    <=/< cost minimization.

    Population members are immutable, so the reference's in-place
    pop[i]['rank'] = ... updates become position-aligned lists
    (:attr:`ranks`, :attr:`population_crowding`) and :attr:`fronts` holds
    **indices** into :attr:`population`, exactly like the reference F.

    Beyond the reference bookkeeping, the state owns all NSGA-II
    population math: per-front crowding distances
    (:meth:`crowding_distances`), the whole-population hypervolume
    indicator (:meth:`hypervolume`), and environmental selection
    (:meth:`select_survivors`).  The co-located :attr:`sampler` only
    samples parents/child specs; :meth:`sample_children` feeds it the
    crowding distances this state computes.

    The state is created **once per run** by :meth:`EmoPrompt._before_train`
    and then driven per step by :meth:`EmoPrompt.train`, which iterates its
    own num_steps (the state knows no loop length)::

        state.initialize_population(initial_population)
        for step in range(1, num_steps + 1):
            child_specs = state.sample_children(state.population,
                                                state.num_children)
            children = generate_and_evaluate_children(child_specs)
            state.advance(children)

    Attributes:
        num_children: Number of children sampled and admitted per step
            (EmoPrompt sets it from its num_candidates).  The
            mutate/combine split of those children is the sampler's
            random per-child p_mutate coin flip — there is no fixed
            crossover/mutation budget.
        pop_size: Target population size — the size the population is
            truncated back to after each generation (reference
            pop_size).
        sampler: EmoPromptSampler used to sample the 2 parent prompts
            and the mutate/combine decision for each child.
        reference_point: Fixed reference point (max orientation, one
            value per task) for :meth:`hypervolume`.  None = zeros.
    """

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    num_children: int = Field(default=1, ge=0)
    pop_size: int = Field(default=20, ge=1)
    sampler: EmoPromptSampler = Field(default_factory=EmoPromptSampler)
    reference_point: Optional[List[float]] = None

    # ------------------------------------------------------------------
    # Mutable NSGA-II state (position-aligned with `population`)
    # ------------------------------------------------------------------

    _population: List[EmoPromptPopulationMember] = PrivateAttr(
        default_factory=list
    )
    _fronts: List[List[int]] = PrivateAttr(default_factory=list)
    _ranks: List[int] = PrivateAttr(default_factory=list)
    _crowding: List[float] = PrivateAttr(default_factory=list)
    _iteration: int = PrivateAttr(default=0)

    # ------------------------------------------------------------------
    # Read-only views
    # ------------------------------------------------------------------

    @property
    def population(self) -> List[EmoPromptPopulationMember]:
        """Current population (sorted by rank asc, crowding desc)."""
        return self._population

    @property
    def iteration(self) -> int:
        """Current NSGA-II iteration (0 after initialization)."""
        return self._iteration

    @property
    def fronts(self) -> List[List[int]]:
        """Pareto fronts as index lists into :attr:`population` (F)."""
        return self._fronts

    @property
    def front_members(self) -> List[List[EmoPromptPopulationMember]]:
        """Pareto fronts as member lists (convenience view of F)."""
        return [
            [self._population[i] for i in front] for front in self._fronts
        ]

    @property
    def ranks(self) -> List[int]:
        """Front rank per population index (position-aligned)."""
        return self._ranks

    @property
    def population_crowding(self) -> List[float]:
        """Crowding distance per population index (position-aligned).

        Cached values of the state's own :attr:`population` (computed by
        :meth:`calc_crowding_distance`).  For an arbitrary population,
        use :meth:`crowding_distances`.
        """
        return self._crowding

    @property
    def pareto_front(self) -> List[EmoPromptPopulationMember]:
        """Members on the first (rank-0) Pareto front."""
        if len(self._fronts) == 0:
            return []
        return [self._population[i] for i in self._fronts[0]]

    # ------------------------------------------------------------------
    # NSGA-II reference methods (adapted to immutable members)
    # ------------------------------------------------------------------

    def initialize_population(
        self,
        population: List[EmoPromptPopulationMember],
    ) -> List[EmoPromptPopulationMember]:
        """Seed the state with the evaluated initial population.

        Mirrors the reference initialization: sort into fronts, compute
        crowding distances, order by (rank, -crowding), and reset the
        iteration counter to 0.

        Args:
            population: Evaluated EmoPromptPopulationMember list.

        Returns:
            The sorted population.
        """
        self._population = list(population)
        self._iteration = 0
        self.non_dominated_sorting()
        self.calc_crowding_distance()
        self.sort_population()
        return self._population

    def non_dominated_sorting(self) -> List[List[int]]:
        """Compute Pareto fronts and ranks of the current population.

        Reference non_dominated_sorting with dominance flipped for
        maximized objectives.  Members without cached fitness metrics are
        ranked behind every real front (a trailing synthetic front).

        Returns:
            self.fronts — index lists into :attr:`population`.
        """
        n: int = len(self._population)
        self._ranks = [0] * n
        indices, X = _objective_matrix(self._population)
        if X.shape[0] == 0:
            self._fronts = [list(range(n))] if n > 0 else []
            return self._fronts
        rank: int = 0
        self._fronts = []
        for front in _non_dominated_fronts(X):
            members: List[int] = [indices[j] for j in front]
            for i in members:
                self._ranks[i] = rank
            self._fronts.append(members)
            rank += 1
        metricless: List[int] = [i for i in range(n) if i not in indices]
        if metricless:
            for i in metricless:
                self._ranks[i] = rank
            self._fronts.append(metricless)
        return self._fronts

    def calc_crowding_distance(
        self,
    ) -> List[EmoPromptPopulationMember]:
        """Crowding distance of each front member (reference formula).

        Delegates the per-front math to the shared
        :func:`_crowding_distance_by_front` helper (used by both
        :meth:`crowding_distances` and this method, so the formula
        cannot drift apart).  Members without cached metrics
        (the trailing synthetic front) keep 0.0.

        Returns:
            :attr:`population` (the reference returns the population it
            annotated in place).
        """
        n: int = len(self._population)
        self._crowding = [0.0] * n
        indices, X = _objective_matrix(self._population)
        if X.shape[0] == 0 or len(self._fronts) == 0:
            return self._population
        row_of = {pop_index: row for row, pop_index in enumerate(indices)}
        metric_fronts: List[List[int]] = [
            [row_of[i] for i in front if i in row_of]
            for front in self._fronts
        ]
        per_row: List[float] = _crowding_distance_by_front(X, metric_fronts)
        for row, pop_index in enumerate(indices):
            self._crowding[pop_index] = per_row[row]
        return self._population

    def sort_population(self) -> List[EmoPromptPopulationMember]:
        """Sort the population by rank (asc) then crowding distance (desc).

        Mirrors the reference sort_population: reorders
        :attr:`population`, ranks, and crowding_distances
        together, then rebuilds :attr:`fronts` as contiguous rank groups
        in the new order.

        Returns:
            The sorted population.
        """
        if len(self._ranks) != len(self._population):
            # Unsorted/foreign state — derive ranks first.
            self.non_dominated_sorting()
            self.calc_crowding_distance()
        order: List[int] = sorted(
            range(len(self._population)),
            key=lambda i: (self._ranks[i], -self._crowding[i]),
        )
        self._population = [self._population[i] for i in order]
        self._ranks = [self._ranks[i] for i in order]
        self._crowding = [self._crowding[i] for i in order]
        if len(self._ranks) == 0:
            self._fronts = []
        else:
            max_rank: int = max(self._ranks)
            self._fronts = [
                [i for i in range(len(self._population))
                 if self._ranks[i] == r]
                for r in range(max_rank + 1)
            ]
        return self._population

    def truncate_population(
        self,
        pop_size: Optional[int] = None,
    ) -> List[EmoPromptPopulationMember]:
        """Truncate the sorted population to pop_size.

        Reference truncate_population: slice the sorted population
        and prune the front index lists that fall beyond the cut.

        Args:
            pop_size: Target size; defaults to :attr:`pop_size`.

        Returns:
            The truncated population.
        """
        if pop_size is None:
            pop_size = self.pop_size
        if len(self._population) <= pop_size:
            return self._population
        self._population = self._population[:pop_size]
        self._ranks = self._ranks[:pop_size]
        self._crowding = self._crowding[:pop_size]
        self._fronts = [
            [i for i in front if i < pop_size] for front in self._fronts
        ]
        self._fronts = [f for f in self._fronts if len(f) > 0]
        return self._population

    # ------------------------------------------------------------------
    # Population-level computation & selection
    # (crowding distances, hypervolume, survivor selection)
    # ------------------------------------------------------------------

    def tournament_info(
        self,
        population: List[EmoPromptPopulationMember],
    ) -> Tuple[List[int], List[float]]:
        """NSGA-II tournament inputs: (ranks, crowding) per member.

        Computes the non-dominated fronts once and derives, for every
        member (position-aligned with *population*): the front rank and
        the per-front crowding distance.  Used by :meth:`sample_children`
        so the sampler's binary tournament can compare rank first and
        crowding distance only on equal ranks.

        Members without cached fitness metrics rank behind the last
        real front and get crowding 0.0.
        """
        n: int = len(population)
        indices, X = _objective_matrix(population)
        if X.shape[0] == 0:
            return [0] * n, [0.0] * n
        fronts: List[List[int]] = _non_dominated_fronts(X)
        ranks: List[int] = [len(fronts)] * n
        for rank, front in enumerate(fronts):
            for j in front:
                ranks[indices[j]] = rank
        crowding: List[float] = [0.0] * n
        per_row: List[float] = _crowding_distance_by_front(X, fronts)
        for row, pop_index in enumerate(indices):
            crowding[pop_index] = per_row[row]
        return ranks, crowding

    def crowding_distances(
        self,
        population: List[EmoPromptPopulationMember],
    ) -> List[float]:
        """Per-member crowding distance, computed for each Pareto front.

        The NSGA-II diversity criterion: members are fast-non-dominated-
        sorted into fronts, and within **each front** the crowding
        distance is the sum over objectives of the normalized neighbor
        distance (next - prev) / (max - min) (front boundaries get
        inf).  Replaces the SMS-EMOA hypervolume contribution that
        the disabled hypervolume_contributions below used to compute.

        Members without cached fitness metrics get distance 0.0
        (they are only admitted defensively when slots remain).
        Delegates to :meth:`tournament_info` (fronts are computed
        once there).
        """
        return self.tournament_info(population)[1]

    def _resolve_reference_point(self, X: np.ndarray) -> np.ndarray:
        """Reference point for the hypervolume indicator (max orientation)."""
        if self.reference_point is not None:
            ref = np.asarray(self.reference_point, dtype=float)
            if ref.shape != (X.shape[1],):
                raise ValueError(
                    "EmoPromptState: reference_point has length "
                    f"{len(ref)}, expected {X.shape[1]} (one value per task)."
                )
            return ref
        return np.zeros(X.shape[1], dtype=float)

    @staticmethod
    def _hv(X: np.ndarray, ref: np.ndarray) -> float:
        """Hypervolume of *X* against *ref* (pymoo min-convention via negation).

        HV_min(-X, -ref) == HV_max(X, ref): points are clipped to the
        reference plane so members slightly worse than a user-supplied
        reference cannot break the indicator.
        """
        if X.shape[0] == 0:
            return 0.0
        F: np.ndarray = np.minimum(-X, -ref)
        return float(HV(ref_point=-ref).do(F))

    def hypervolume(
        self,
        population: List[EmoPromptPopulationMember],
    ) -> float:
        """Hypervolume indicator of the whole population.

        All objectives are maximized (Metric.normalized_score); the
        reference point is :attr:`reference_point` when set, otherwise the
        origin (zeros per task).  Returns 0.0 when the
        population is empty or no member has cached metrics.
        """
        _, X = _objective_matrix(population)
        if X.shape[0] == 0:
            return 0.0
        return self._hv(X, self._resolve_reference_point(X))

    # NOTE: the SMS-EMOA-style hypervolume-contribution criterion below
    # is deliberately disabled.  EmoPrompt implements NSGA-II, whose
    # diversity criterion is the crowding distance (computed per Pareto
    # front), not the hypervolume contribution of SMS-EMOA.  The
    # NSGA-II-correct replacement is :meth:`crowding_distances`; the old
    # implementation is kept commented out for reference.
    #
    # def hypervolume_contributions(
    #     self,
    #     population: List[EmoPromptPopulationMember],
    # ) -> List[float]:
    #     """Per-member hypervolume contribution HV(P) - HV(P \ {i}).
    #
    #     Contribution measures how much of the dominated hypervolume is
    #     lost when member *i* is removed from the population — the
    #     crowding criterion of SMS-EMOA.  EmoPrompt's NSGA-II uses the
    #     standard crowding distance instead (see
    #     :meth:`crowding_distances`).  Members without cached fitness
    #     metrics get contribution 0.0.
    #     """
    #     contributions: List[float] = [0.0] * len(population)
    #     indices, X = _objective_matrix(population)
    #     if X.shape[0] == 0:
    #         return contributions
    #     ref = self._resolve_reference_point(X)
    #     total: float = self._hv(X, ref)
    #     for j, i in enumerate(indices):
    #         mask = np.ones(X.shape[0], dtype=bool)
    #         mask[j] = False
    #         contributions[i] = total - self._hv(X[mask], ref)
    #     return contributions

    def select_survivors(
        self,
        population: List[EmoPromptPopulationMember],
        n: int,
    ) -> List[EmoPromptPopulationMember]:
        """Reduce the combined pool to the top-*n* members (NSGA-II).

        Environmental selection as in standard NSGA-II: non-dominated
        sorting admits whole fronts in rank order; the critical front
        (the first that does not fit entirely) is trimmed by crowding
        distance (descending, so inf-distance front boundaries are
        admitted first).

        Members without cached fitness metrics are treated as worst: they
        only survive if slots remain after all non-dominated fronts.

        Args:
            population: Combined pool (current population + evaluated
                children).
            n: Number of survivors (typically len(population)).

        Returns:
            The surviving n members in admission order.
        """
        if n >= len(population):
            return list(population)
        crowding: List[float] = self.crowding_distances(population)
        indices, X = _objective_matrix(population)
        survivors: List[EmoPromptPopulationMember] = []
        if X.shape[0] == 0:
            return list(population)[:n]
        for front in _non_dominated_fronts(X):
            if len(survivors) + len(front) <= n:
                survivors.extend(population[indices[j]] for j in front)
                continue
            remaining: int = n - len(survivors)
            ranked: List[int] = sorted(
                front,
                key=lambda j: crowding[indices[j]],
                reverse=True,
            )
            survivors.extend(population[indices[j]] for j in ranked[:remaining])
            break
        # Defensive: members without cached metrics fill any leftover slots.
        if len(survivors) < n:
            survivor_ids = {id(m) for m in survivors}
            for member in population:
                if len(survivors) >= n:
                    break
                if id(member) not in survivor_ids:
                    survivors.append(member)
        return survivors

    def sample_children(
        self,
        population: List[EmoPromptPopulationMember],
        num_children: int,
    ) -> List[EmoPromptChildSpec]:
        """Sample num_children child specs via the co-located sampler.

        Computes the NSGA-II tournament inputs (ranks + crowding
        distances) of *population* once via :meth:`tournament_info`,
        then asks :attr:`sampler` to produce the child specs (the
        sampler itself performs no population math).

        Raises:
            ValueError: If the population has fewer than 2 members.
        """
        ranks: List[int]
        crowding: List[float]
        ranks, crowding = self.tournament_info(population)
        return self.sampler.sample_children(
            population, num_children, ranks, crowding,
        )

    # ------------------------------------------------------------------
    # NSGA-II generation step (reference main loop, one iteration)
    # ------------------------------------------------------------------

    def advance(
        self,
        children: List[EmoPromptPopulationMember],
    ) -> List[EmoPromptPopulationMember]:
        """Merge evaluated children into the population and advance one
        NSGA-II generation.

        The per-step truncation entry point driven by
        :meth:`EmoPrompt.train`: pools the current population with the
        evaluated *children*, recomputes fronts and crowding, sorts, and
        truncates back to :attr:`pop_size`.  Mirrors the reference
        main-loop block::

            pop = pop + popc + popm
            pop, F = non_dominated_sorting(pop)
            pop = calc_crowding_distance(pop, F)
            pop, F = sort_population(pop)
            pop, F = truncate_population(pop, F)

        Args:
            children: The evaluated children of this generation (sampled
                via :meth:`sample_children` and generated by the
                optimizer LLM).

        Returns:
            The new (sorted, truncated) population.
        """
        self._population = self._population + list(children)
        self.non_dominated_sorting()
        self.calc_crowding_distance()
        self.sort_population()
        self.truncate_population()
        self._iteration += 1
        return self._population

    def __repr__(self) -> str:
        return (
            f"EmoPromptState(iteration={self._iteration}, "
            f"pop={len(self._population)}/{self.pop_size}, "
            f"n_fronts={len(self._fronts)}, "
            f"pareto={len(self.pareto_front)})"
        )


# ---------------------------------------------------------------------------
# EmoPrompt Optimizer (LLM mutation / combination of a child spec)
# ---------------------------------------------------------------------------


class EmoPromptOptimizer(PromptOptimizer):
    """EmoPrompt-specific optimizer: mutate or combine based on a child spec.

    Unlike the linear optimizers (which transform gradients into a new
    prompt), the EmoPrompt optimizer consumes the **parent-selection
    outcome** of one child — an :class:`EmoPromptChildSpec` — and asks the
    LLM to perform the evolutionary operator encoded in
    spec["decision"]:

    - "mutate" — mutation prompt #3, "Generate a variation of the
      following prompt while keeping the semantic meaning."  A single
      parent prompt (the binary-tournament winner) is varied.
    - "combine" — crossover, "One prompt is: ..., another prompt is: ...
      Analyze the prompts and generate a better prompt based on this
      analysis.", then one of the three paper mutation prompts
      (:data:`MUTATION_PROMPTS`, drawn uniformly) applied to the
      crossover result (paper.tex:158).

    All meta-prompts ask for the shared structured JSON (each task's
    instruction plus one description per frozen label), so
    :meth:`parse_meta_prompt_response` reuses the shared structured
    instruction parser.

    Aliases: "emo_prompt", "emoprompt".
    """

    aliases = ["emo_prompt", "emoprompt"]

    # ------------------------------------------------------------------
    # Meta-prompt builders
    # ------------------------------------------------------------------

    @staticmethod
    def _render_instruction_lines(prompt: PromptTemplate) -> str:
        """Render the per-task structured instructions of one parent prompt as JSON."""
        return render_current_instructions(prompt=prompt, tasks=prompt.tasks)

    @staticmethod
    def _task_names_json(tasks: List[Task]) -> str:
        """JSON-encoded list of task names for the expected-response format."""
        return json.dumps([t.task_name for t in tasks])

    def _build_mutate_meta_prompt(
        self,
        *,
        parent: PromptTemplate,
        tasks: List[Task],
        mutation_prompt_index: int = DEFAULT_MUTATION_PROMPT_INDEX,
    ) -> str:
        """Mutation meta-prompt: apply paper mutation prompt ``mutation_prompt_index`` to *parent*.

        Shows only the per-task structured instructions, not the full
        skeleton, and asks for the shared structured JSON.
        """
        if mutation_prompt_index not in MUTATION_PROMPTS:
            raise ValueError(
                f"EmoPromptOptimizer: mutation_prompt_index must be one of "
                f"{sorted(MUTATION_PROMPTS)}, got {mutation_prompt_index!r}."
            )
        lines: str = self._render_instruction_lines(parent)
        return (
            f"You are a serial Prompt Optimizer. {MUTATION_PROMPTS[mutation_prompt_index]}\n\n"
            "## Prompt:\n"
            f"{lines}\n\n"
            "Return ONLY the structured JSON, without the skeleton or output format.\n"
            + render_output_schema(prompt=parent, tasks=tasks)
        )

    def _build_combine_meta_prompt(
        self,
        *,
        child_spec: EmoPromptChildSpec,
        tasks: List[Task],
    ) -> str:
        """Combination meta-prompt: analyze both parents, produce one better prompt.

        Shows only the per-task structured instructions of each parent, not
        the full skeleton, and asks for the shared structured JSON.
        """
        prompt_1: PromptTemplate = child_spec["prompts"][0]
        prompt_2: PromptTemplate = child_spec["prompts"][1]
        lines_1: str = self._render_instruction_lines(prompt_1)
        lines_2: str = self._render_instruction_lines(prompt_2)
        return (
            "You are a serial Prompt Optimizer.\n\n"
            "One prompt is:\n"
            f"{lines_1}\n\n"
            "Another prompt is:\n"
            f"{lines_2}\n\n"
            "Analyze the prompts and generate a better prompt based on this "
            "analysis: a concise instruction and a one-line description per label.\n\n"
            "Return ONLY the structured JSON, without the skeleton or output format.\n"
            + render_output_schema(prompt=prompt_1, tasks=tasks)
        )

    # ------------------------------------------------------------------
    # PromptOptimizer interface
    # ------------------------------------------------------------------

    @validate
    def create_meta_prompt(
        self,
        *,
        gradients: Dict[Task, List[TextGradient]],
        current_prompt: PromptTemplate,
        tasks: List[Task],
        trajectory: Optional[PromptTrajectory] = None,
        batch: Optional[Batch] = None,
        task_demonstrations: Optional[List[DatasetSample]] = None,
        input_col_labels: Optional[Dict[str, str]] = None,
        predictions: Optional[List[PredictionResult]] = None,
        ground_truths: Optional[List[DatasetSample]] = None,
        optimizer_task_strategy: Optional[str] = None,
        **kwargs: Any,
    ) -> str:
        """Build the meta-prompt of one LLM operator call.

        kwargs["operation"] selects the operator: "mutation" applies
        mutation prompt kwargs["mutation_prompt_index"] to
        *current_prompt*; "crossover" combines both parents of
        kwargs["child_spec"].

        Raises:
            ValueError: If the operation is unknown or its inputs are missing.
        """
        operation: Optional[str] = kwargs.get("operation")
        if operation == "mutation":
            return self._build_mutate_meta_prompt(
                parent=current_prompt, tasks=tasks,
                mutation_prompt_index=kwargs.get("mutation_prompt_index", DEFAULT_MUTATION_PROMPT_INDEX),
            )
        if operation == "crossover":
            child_spec: Optional[EmoPromptChildSpec] = kwargs.get("child_spec")
            if child_spec is None or len(child_spec["prompts"]) != 2:
                raise ValueError(
                    "EmoPromptOptimizer: crossover requires child_spec with 2 parent prompts."
                )
            return self._build_combine_meta_prompt(child_spec=child_spec, tasks=tasks)
        raise ValueError(
            f"EmoPromptOptimizer: unknown operation {operation!r}. Must be 'mutation' or 'crossover'."
        )

    @validate
    def parse_meta_prompt_response(
        self, *, response: str, tasks: List[Task], current_prompt: PromptTemplate, **kwargs: Any,
    ) -> Dict[str, TaskInstruction]:
        """Parse the shared structured optimizer contract."""
        return parse_structured_instructions(response=response, prompt=current_prompt, tasks=tasks)

    # ------------------------------------------------------------------
    # Child generation entry point
    # ------------------------------------------------------------------

    def optimize_child(
        self,
        *,
        child_spec: EmoPromptChildSpec,
        llm_pool: Any,
        tasks: List[Task],
        verbosity: int = 1,
    ) -> EmoPromptChildResult:
        """Generate ONE child prompt from the sampled parent(s).

        - "mutate": mutation prompt #3 applied to the single parent
          (1 LLM call).
        - "combine": crossover of both parents, then a mutation prompt
          drawn uniformly from the paper's three applied to the crossover
          result (2 LLM calls; paper.tex:158, Fig. 1).  The child is the
          mutated prompt.

        New prompts inherit the structural template (skeleton, input
        column labels) from the first parent prompt.  A failure in either
        call raises, so the caller drops the child.

        Args:
            child_spec: EmoPromptChildSpec with 1 parent prompt
                ("mutate") or 2 ("combine").
            llm_pool: Optimizer LLM pool.
            tasks: Tasks to produce instructions for.
            verbosity: Logging level.

        Returns:
            EmoPromptChildResult with the final mutation call, the
            crossover call (combine only) and the mutation prompt index.
        """
        if len(child_spec["prompts"]) == 0:
            raise ValueError(
                "EmoPromptOptimizer.optimize_child: child_spec has no "
                "parent prompts."
            )
        decision = EmoChildDecision(child_spec["decision"])
        crossover: Optional[OptimizerResult] = None
        if decision == EmoChildDecision.MUTATE:
            parent: PromptTemplate = child_spec["prompts"][0]
            mutation_prompt_index: int = DEFAULT_MUTATION_PROMPT_INDEX
        elif decision == EmoChildDecision.COMBINE:
            crossover = self.optimize(
                gradients={}, current_prompt=child_spec["prompts"][0], tasks=tasks,
                llm_pool=llm_pool, verbosity=verbosity, operation="crossover", child_spec=child_spec,
            )
            parent = crossover.new_prompt
            mutation_prompt_index = _random.choice(sorted(MUTATION_PROMPTS))
        else:
            raise ValueError(f"EmoPromptOptimizer: unknown decision {decision!r}.")
        mutation: OptimizerResult = self.optimize(
            gradients={}, current_prompt=parent, tasks=tasks, llm_pool=llm_pool,
            verbosity=verbosity, operation="mutation", mutation_prompt_index=mutation_prompt_index,
        )
        return EmoPromptChildResult(
            new_prompt=mutation.new_prompt, meta_prompt=mutation.meta_prompt,
            raw_response=mutation.raw_response, crossover=crossover,
            mutation_prompt_index=mutation_prompt_index,
        )


# ---------------------------------------------------------------------------
# EmoPrompt Algorithm
# ---------------------------------------------------------------------------


class EmoPrompt(PromptAlgorithm):
    """EmoPrompt: multi-objective evolutionary prompt optimization (NSGA-II).

    Implements the EmoPrompt algorithm (Baumann & Kramer, EvoApplications
    2024, doi:10.1007/978-3-031-56855-8_13) on top of the base
    PromptAlgorithm: a population of
    :class:`EmoPromptPopulationMember` is evolved with NSGA-II where each
    member's objective vector is its per-task fitness metric
    (Metric.normalized_score per task).

    Loop (per step, :meth:`train`, iterating its own num_steps)::

        state.initialize_population(initial_population)
        for step in range(1, num_steps + 1):
            child_specs = state.sample_children(state.population,
                                                state.num_children)
            children = generate_and_evaluate_children(child_specs)
            state.advance(children)

    where :class:`EmoPromptState` is created once and only maintains the
    NSGA-II bookkeeping:

    1. **Sample children** — :meth:`EmoPromptState.sample_children` (via
       the co-located :class:`EmoPromptSampler`) draws 2 parents per
       child; a coin flip decides mutation (binary-tournament winner)
       vs combination (both parents).
    2. **Generate** — :meth:`EmoPromptOptimizer.optimize_child` asks the
       optimizer LLM to mutate the single parent, or to cross over both
       parents and mutate the result.
    3. **Evaluate** — each child predicts on the fixed training batch and
       caches per-task fitness metrics + per-sample predictions.
    4. **Advance** — :meth:`EmoPromptState.advance` pools parents +
       children and truncates the population back to
       :attr:`population_size` members via NSGA-II selection.

    Explicit evaluation uses the **rank-0 Pareto front as an
    ensemble**: every front member predicts every test sample; per task,
    the member predictions are aggregated per
    :attr:`aggregation_mode` — "auto" (default) applies the
    spec-driven rule (discrete outputs with TaskOutputSpec.num_classes
    > 0 are majority-voted with ties broken deterministically by front
    order, continuous outputs with num_classes == 0 are arithmetic
    means), while "majority_vote" and "mean" force one rule for every
    task.

    Key hyperparameters:
        initial_prompts: Seed prompts provided by the user.
        population_size: Target population size after each selection
            (default: 5).
        steps: Number of evolution steps the train loop runs
            (required, no default).
        num_candidates: Number of children generated per step (base field).
        sampler.p_mutate: Mutation-path probability per child (default 0.5).
        reference_point: Hypervolume reference point (default: zeros).

    Aliases: "emo_prompt", "emoprompt".
    """

    aliases = ["emo_prompt", "emoprompt"]

    # ------------------------------------------------------------------
    # Evolutionary configuration
    # ------------------------------------------------------------------

    # Seed prompts — the initial population before the loop starts.  When
    # empty, train() falls back to the single initial_prompt argument.
    initial_prompts: List[PromptTemplate] = Field(default_factory=list)

    # Target population size after each NSGA-II environmental selection.
    population_size: int = Field(default=5, ge=2)

    # Number of evolution steps the train() loop runs.  Required (no
    # default); 0 is allowed for evaluation-only instances.
    steps: int = Field(ge=0)

    # How the Pareto-front ensemble aggregates the per-member predictions
    # of each task (see _aggregate_task_values):
    #   "auto"           — spec-driven: majority vote for discrete outputs
    #                      (TaskOutputSpec.num_classes > 0), arithmetic
    #                      mean for continuous outputs (num_classes == 0).
    #   "majority_vote"  — modal value for every task (deterministic
    #                      first-seen tie-break in front order).
    #   "mean"           — arithmetic mean for every task (falls back to
    #                      majority vote on non-numeric values).
    aggregation_mode: AggregationMode = AggregationMode.AUTO

    # Per-task fitness metric configuration (resolution order:
    # fitness_metric_overrides > task_losses > fallback "mae").
    dataset_name: Optional[str] = None
    task_losses: Dict[str, str] = Field(default_factory=dict)
    fitness_metric_overrides: Dict[str, str] = Field(default_factory=dict)

    # Components — EmoPrompt does not use textual feedback or gradients.
    loss_computer: Dict[str, Any] = Field(
        default_factory=lambda: {"name": "task-level"},
    )
    # EmoPrompt performs no gradient step (train() is fully overridden and
    # never instantiates a GradientComputer); "none" marks the component as
    # unused in the logged run config.
    gradient_computer: Dict[str, Any] = Field(
        default_factory=lambda: {"name": "none"},
    )
    prompt_optimizer: Dict[str, Any] = Field(
        default_factory=lambda: {"name": "emo_prompt"},
    )
    loss_llm: Optional[Any] = None
    gradient_llm: Optional[Any] = None

    # LLM temperatures (deterministic task predictions, creative optimizer).
    task_llm_temperature: Optional[float] = Field(default=0.0, ge=0.0, le=2.0)
    optimizer_llm_temperature: Optional[float] = Field(default=1.0, ge=0.0, le=2.0)

    # NSGA-II sampling configuration (p_mutate = mutation-path
    # probability).  The sampler only draws parents/child specs; all
    # population math (crowding, hypervolume, selection) lives on
    # _state (see reference_point below).
    sampler: EmoPromptSampler = Field(default_factory=EmoPromptSampler)

    # Fixed hypervolume reference point (max orientation, one value per
    # task), forwarded to the NSGA-II state.  None = zeros per task.
    reference_point: Optional[List[float]] = None

    # ------------------------------------------------------------------
    # Population state
    # ------------------------------------------------------------------

    # Current population — the single source of truth.  Replaced in place
    # (slice assignment) after each NSGA-II selection.
    population: List[EmoPromptPopulationMember] = Field(default_factory=list)

    # NSGA-II bookkeeping (fronts/ranks/crowding).  Created once per run
    # in _before_train and driven per step by train().
    _state: Optional[EmoPromptState] = PrivateAttr(default=None)

    # Children of the most recent step (for logging/serialization).
    _last_children: List[EmoPromptPopulationMember] = PrivateAttr(
        default_factory=list,
    )

    # Monotonic run-unique member id counter.  Reset at the start of
    # every run (in _before_train); seeds and children draw the next
    # value via _new_member_id, so an id identifies exactly one member
    # for the whole run and is never recycled across steps.
    _next_member_id: int = PrivateAttr(default=0)

    supports_resume: ClassVar[bool] = True
    score_empty_task_as_worst: ClassVar[bool] = True

    # Leak-free training rows of the current run (validation rows removed).
    _train_rows: Optional[pd.DataFrame] = PrivateAttr(default=None)

    # ------------------------------------------------------------------
    # Pre/post initialization
    # ------------------------------------------------------------------

    @classmethod
    def pre_initialize(cls, data: dict) -> None:
        """Sync base-class fields with EmoPrompt's evolutionary config.

        The loss/gradient batch sizes default to batch_size (fitness is
        computed on the whole batch as one unit).  The unused loss and
        gradient LLMs are forced to None.
        """
        batch_size = data.get("batch_size")
        if batch_size is not None:
            if data.get("loss_batch_size") is None:
                data["loss_batch_size"] = batch_size
            if data.get("gradient_batch_size") is None:
                data["gradient_batch_size"] = batch_size
        if data.get("loss_llm") is not None:
            warnings.warn(
                "EmoPrompt does not use a loss LLM (scoring is "
                "programmatic). The provided loss_llm will be ignored and "
                "set to None.",
                stacklevel=2,
            )
        data["loss_llm"] = None
        if data.get("gradient_llm") is not None:
            warnings.warn(
                "EmoPrompt does not use a gradient LLM. The provided "
                "gradient_llm will be ignored and set to None.",
                stacklevel=2,
            )
        data["gradient_llm"] = None

    def post_initialize(self) -> None:
        """Validate batch-size consistency with the fixed training batch."""
        if self.loss_batch_size != self.batch_size:
            raise ValueError(
                f"EmoPrompt requires loss_batch_size == batch_size "
                f"(got loss_batch_size={self.loss_batch_size}, "
                f"batch_size={self.batch_size})."
            )
        if self.gradient_batch_size != self.batch_size:
            raise ValueError(
                f"EmoPrompt requires gradient_batch_size == batch_size "
                f"(got gradient_batch_size={self.gradient_batch_size}, "
                f"batch_size={self.batch_size})."
            )

    # ------------------------------------------------------------------
    # Pareto front
    # ------------------------------------------------------------------

    @property
    def pareto_front(self) -> List[EmoPromptPopulationMember]:
        """Rank-0 (non-dominated) members of the current population.

        Uses the NSGA-II bookkeeping state when available; otherwise
        computes the first front directly from the cached metrics.  When
        no member has cached metrics, the whole population is returned so
        evaluation still has something to work with.
        """
        if self._state is not None and len(self._state.pareto_front) > 0:
            return self._state.pareto_front
        _, X = _objective_matrix(self.population)
        if X.shape[0] == 0:
            return list(self.population)
        front_indices: List[int] = _non_dominated_fronts(X)[0]
        return [self.population[i] for i in front_indices]

    # ------------------------------------------------------------------
    # Fitness metric resolution (objectives = per-task fitness metrics)
    # ------------------------------------------------------------------

    def _resolve_fitness_metric_name(self, task_name: str) -> str:
        """Pick the metric class used in performance_list for *task_name*.

        Order of precedence (same as EvoPrompt):
        1. fitness_metric_overrides[task_name] (per-task override)
        2. task_losses[task_name] (the algorithm's configured loss)
        3. "mae" — the algorithm's fallback for all tasks
        """
        if task_name in self.fitness_metric_overrides:
            return self.fitness_metric_overrides[task_name]
        if task_name in self.task_losses:
            return self.task_losses[task_name]
        return "mae"

    def _to_fitness_metric(self, fb_metric: Metric, task_name: str) -> Metric:
        """Re-cast fb_metric to the fitness metric class for *task_name*.

        The original value is preserved so the cached objective
        reflects the same evaluation result; only the metric class (and
        thus optimization_direction / normalized_score) changes.
        """
        fitness_name: str = self._resolve_fitness_metric_name(task_name)
        if fb_metric.name == fitness_name:
            return fb_metric
        fitness_cls = Metric.get_subclass(fitness_name)
        try:
            return fitness_cls(value=fb_metric.value)
        except Exception:
            return self._worst_fitness_metric(task_name)

    def _evaluate_prompt_on_batch(
        self,
        *,
        prompt: PromptTemplate,
        batch: Batch,
        predictor: TaskPredictor,
        loss_comp: LossComputer,
        verbosity: int,
    ) -> Tuple[List[PredictionResult], List[Metric]]:
        """Predict + compute per-task fitness metrics for one prompt.

        The numeric-only feedback of the task-level loss computer is
        converted into the positional performance_list (one fitness
        Metric per task, in task order).

        Returns:
            (predictions, performance_list).
        """
        context: Dict[str, Any] = self._get_algorithm_context(0)
        predictions: List[PredictionResult] = predictor.predict(
            batch, prompt, self.task_llm, verbosity=verbosity,
            **self._predictor_kwargs(prompt=prompt), **context,
        )
        feedbacks = loss_comp.compute(
            predictions=predictions,
            ground_truths=batch.samples,
            tasks=self.tasks,
            prompt_template=prompt,
            llm_pool=None,
            loss_batch_size=self.loss_batch_size,
            verbosity=verbosity,
            **context,
        )
        performance: List[Metric] = []
        for task in self.tasks:
            task_fbs: List[NumericFeedback] = [
                fb for fb in feedbacks.get(task, [])
                if isinstance(fb, NumericFeedback)
            ]
            if len(task_fbs) > 0:
                performance.append(
                    self._to_fitness_metric(task_fbs[0].metric, task.task_name),
                )
            else:
                performance.append(self._worst_fitness_metric(task.task_name))
        return predictions, performance

    def _worst_fitness_metric(self, task_name: str) -> Metric:
        """The fitness metric of *task_name* at its worst value (no usable predictions)."""
        metric_cls = Metric.get_subclass(self._resolve_fitness_metric_name(task_name))
        value_range = self._empty_task_config(task_name=task_name).get("value_range")
        return metric_cls(value=metric_cls.worst_value(
            value_range=tuple(value_range) if value_range is not None else None,
        ))

    # ------------------------------------------------------------------
    # Child generation & evaluation (LLM-driven; the state stays pure)
    # ------------------------------------------------------------------

    def _generate_children(
        self,
        *,
        child_specs: List[EmoPromptChildSpec],
        optimizer: EmoPromptOptimizer,
    ) -> List[Tuple[EmoPromptChildSpec, OptimizerResult]]:
        """Generate one new prompt per child spec via the optimizer LLM.

        Generation failures warn and are skipped (the child is dropped,
        not retried).  Kept separate from :meth:`_evaluate_children` so
        LLM-driven generation and batch evaluation are two distinct steps
        of the :meth:`train` loop.

        Args:
            child_specs: Sampled child specs (decision + parent
                prompts + parent ids) from
                :meth:`EmoPromptState.sample_children`.
            optimizer: The EmoPromptOptimizer (mutate/combine).

        Returns:
            (child_spec, optimizer_result) pairs, in spec order, for every
            successfully generated child.  The spec is kept so the
            caller can trace each generated prompt back to its parents
            and the mutate/combine decision.
        """
        generated: List[Tuple[EmoPromptChildSpec, OptimizerResult]] = []
        for ci, spec in enumerate(child_specs):
            try:
                result: OptimizerResult = optimizer.optimize_child(
                    child_spec=spec,
                    llm_pool=self.optimizer_llm,
                    tasks=self.tasks,
                    verbosity=self.verbosity if ci == 0 else 0,
                )
            except (ValueError, RuntimeError) as exc:
                if self.verbosity >= 1:
                    warnings.warn(
                        f"Child {ci + 1}/{len(child_specs)} generation "
                        f"failed: {format_exception_msg(exc)}",
                        stacklevel=2,
                    )
                continue
            generated.append((spec, result))
        return generated

    def _evaluate_children(
        self,
        *,
        generated: List[Tuple[EmoPromptChildSpec, OptimizerResult]],
        batch: Batch,
        predictor: TaskPredictor,
        loss_comp: LossComputer,
        step: int,
    ) -> List[EmoPromptPopulationMember]:
        """Evaluate every generated child on the training batch.

        Each (child_spec, optimizer_result) pair from :meth:`_generate_children`
        is evaluated via :meth:`_evaluate_prompt_on_batch` and wrapped as
        an :class:`EmoPromptPopulationMember`; evaluation failures warn
        and are skipped.

        Args:
            generated: (child_spec, optimizer_result) pairs to evaluate.
            batch: The (fixed) training batch to evaluate on.
            predictor: Task predictor used for per-sample predictions.
            loss_comp: Loss computer producing the per-task fitness.
            step: Current evolution step (member metadata).

        Returns:
            The evaluated children, in the order they were generated.
        """
        children: List[EmoPromptPopulationMember] = []
        for ci, (spec, result) in enumerate(generated):
            child_prompt: PromptTemplate = result.new_prompt
            decision: str = spec["decision"]
            try:
                predictions, performance = self._evaluate_prompt_on_batch(
                    prompt=child_prompt,
                    batch=batch,
                    predictor=predictor,
                    loss_comp=loss_comp,
                    verbosity=0,
                )
            except Exception as exc:
                if self.verbosity >= 1:
                    warnings.warn(
                        f"Child {ci + 1}/{len(generated)} evaluation "
                        f"failed: {format_exception_msg(exc)}",
                        stacklevel=2,
                    )
                continue
            member = EmoPromptPopulationMember(
                member_id=self._new_member_id(),
                prompt_template=child_prompt,
                predictions=(
                    EmoPromptPopulationMember.predictions_from_results(
                        predictions,
                    )
                ),
                performance_list=performance,
                metadata={
                    "step": step,
                    "decision": decision,
                    "source": "child",
                    "child_index": ci + 1,
                    "parent_ids": list(spec.get("parent_ids", [])),
                    "meta_prompt": result.meta_prompt,
                    "raw_response": result.raw_response,
                },
            )
            children.append(member)
            if self.verbosity >= 2:
                print(
                    f"  [EmoPrompt] Child {len(children)} "
                    f"({decision}) "
                    f"parents={list(spec.get('parent_ids', []))} "
                    f"fitness={member.fitness_score:.4f}"
                )
        return children

    def _new_member_id(self) -> int:
        """Draw the next run-unique member id from the monotonic counter.

        Seeds and children both allocate their ids here, so an id
        identifies exactly one member for the whole run — parents,
        children, and survivors never share or recycle ids.
        """
        member_id: int = self._next_member_id
        self._next_member_id += 1
        return member_id

    # ------------------------------------------------------------------
    # Population seeding (hook: called once at the start of train())
    # ------------------------------------------------------------------

    def _before_train(
        self,
        *,
        dataset: Dataset,
        initial_prompt: PromptTemplate,
    ) -> None:
        """Seed the population: evaluate every initial prompt on the fixed train batch.

        Called once at the start of train().  Each seed prompt is
        evaluated on the (fixed) training batch and wrapped as an
        :class:`EmoPromptPopulationMember`; the NSGA-II bookkeeping state
        is then initialized from the seeded population.
        """
        seeds: List[PromptTemplate] = (
            list(self.initial_prompts)
            if len(self.initial_prompts) > 0
            else [initial_prompt]
        )
        predictor: TaskPredictor = TaskPredictor.of(self.task_predictor["name"])
        loss_comp: LossComputer = LossComputer.of(self.loss_computer["name"])
        train_data: pd.DataFrame = (
            self._train_rows if self._train_rows is not None else self._prepare_splits(dataset=dataset)
        )
        seed_batch: Batch = self._sample_batch(
            data=train_data, dataset=dataset, step=0,
        )

        if self.verbosity >= 1:
            print(
                f"\n[EmoPrompt] Seeding population with {len(seeds)} initial "
                f"prompt(s) on {len(seed_batch.samples)} train samples..."
            )

        self.population[:] = []
        self._last_children[:] = []
        self._next_member_id = 0
        for idx, seed_prompt in enumerate(seeds):
            try:
                predictions, performance = self._evaluate_prompt_on_batch(
                    prompt=seed_prompt,
                    batch=seed_batch,
                    predictor=predictor,
                    loss_comp=loss_comp,
                    verbosity=self.verbosity,
                )
            except Exception as exc:
                warnings.warn(
                    f"EmoPrompt: seed prompt {idx + 1}/{len(seeds)} failed "
                    f"evaluation: {exc}",
                    stacklevel=2,
                )
                if self.verbosity >= 2:
                    traceback.print_exc()
                continue
            member = EmoPromptPopulationMember(
                member_id=self._new_member_id(),
                prompt_template=seed_prompt,
                predictions=EmoPromptPopulationMember.predictions_from_results(
                    predictions,
                ),
                performance_list=performance,
                metadata={"seed_index": idx, "source": "initial_prompt"},
            )
            self.population.append(member)
            if self.verbosity >= 1:
                print(
                    f"  [EmoPrompt] Seed {idx + 1}/{len(seeds)} added — "
                    f"fitness={member.fitness_score:.4f}"
                )

        if len(self.population) == 0:
            raise RuntimeError(
                "EmoPrompt: all initial prompts failed evaluation; cannot "
                "seed the population."
            )

        # Initialize the NSGA-II bookkeeping (fronts/ranks/crowding).
        # The state is created ONCE per run; train() drives it per step
        # via sample_children()/advance() instead of rebuilding it.
        self._state = EmoPromptState(
            pop_size=self.population_size,
            num_children=self.num_candidates,
            sampler=self.sampler,
            reference_point=self.reference_point,
        )
        self._state.initialize_population(self.population)
        self.population[:] = self._state.population
        if self.verbosity >= 1:
            print(
                f"[EmoPrompt] Population seeded: {len(self.population)} "
                f"members (target={self.population_size})"
            )

    # ------------------------------------------------------------------
    # train() override — NSGA-II evolutionary loop
    # ------------------------------------------------------------------

    @validate
    def train(
        self,
        dataset: Dataset,
        initial_prompt: PromptTemplate,
        output_dir: Optional[str] = None,
        start_step: int = 1,
        resume: bool = False,
    ) -> Dict[str, Any]:
        """EmoPrompt training loop — NSGA-II over prompt candidates.

        The population is seeded and evaluated on the fixed training batch
        in :meth:`_before_train`.  Each step then:

        1. Samples num_candidates child specs (mutate vs combine,
           with the sampled parent member ids).
        2. Generates each child prompt via the optimizer LLM.
        3. Evaluates each child on the (fixed) training batch.
        4. Pools parents + children and selects the top
           population_size members via NSGA-II environmental
           selection (crowding-distance trimming).

        After the selection, one ``run_logs/step_NNNN.parquet`` ledger
        is written per step, holding one row per generated child
        prompt (``child_index`` = 1-based position among this step's
        successfully generated children, matching the ``child_index``
        metadata stamped on the corresponding evaluated member;
        the numbering resets every step, so run-unique identity is
        ``member_id``, not ``child_index``); each row
        carries the step-level page (batch, algorithm context,
        post-selection algorithm state, evaluation when present) plus
        that child's lineage — decision (mutate/combine), parent ids
        and prompts, the generated prompt, its fitness, and whether it
        survived environmental selection.

        A population-state snapshot is also written per step (plus once
        for the seeded baseline as step 0) as
        ``pareto_fronts/pareto_front_<step>.parquet`` — one row per
        unique prompt evaluated at the step (the post-selection
        population plus the generated children that did not survive,
        with no repeated member ids), covering every front
        (rank 0, 1, ...).
        Each row carries the member's input-system (skeleton, input
        labels, output formats), its rendered instruction prompt,
        task-wise performance and average performance, plus
        per-training-sample records with the full prompt (instruction +
        sample), the train-set prediction, and the ground truths.

        During explicit evaluation, the rank-0 Pareto front is
        evaluated as an ensemble on the test split (majority vote for
        discrete tasks, mean for continuous tasks).

        Args:
            dataset: Dataset object with train/test data.
            initial_prompt: Structural template (skeleton, input labels)
                used when no initial_prompts are given; also the
                fallback seed.
            output_dir: Optional output directory (auto-generated if None).
            start_step: Optimization step to start/resume from (default: 1).
                Ignored when ``resume`` finds a previous run.
            resume: Restart an interrupted run in ``output_dir`` at its first
                unfinished (failed) step. The surviving population of the last
                completed step is restored from its
                ``pareto_fronts/pareto_front_<step>.parquet`` snapshot without
                re-scoring; a failure in step 1 re-seeds the population.

        Returns:
            Dict with run_id, run_config, output_dir,
            pareto_front (List[EmoPromptPopulationMember]), run_logs.
            EmoPrompt returns no single final_prompt — the rank-0
            Pareto front of the final population is the result.
        """
        run_id: str = datetime.now().strftime("%Y%m%d_%H%M%S")
        resume_point: Optional[ResumePoint] = self._resume_point(
            output_dir=output_dir, resume=resume,
        )
        if resume_point is not None:
            start_step = resume_point.start_step

        if self.loss_batch_size is None:
            raise ValueError(
                f"{self.__class__.__name__}: loss_batch_size is None. "
                f"Either pass it explicitly or use an algorithm subclass "
                f"that sets it automatically via pre_initialize."
            )
        if self.gradient_batch_size is None:
            raise ValueError(
                f"{self.__class__.__name__}: gradient_batch_size is None. "
                f"Either pass it explicitly or use an algorithm subclass "
                f"that sets it automatically via pre_initialize."
            )

        _substep_delay: Optional[float] = self.substep_delay
        if _substep_delay is None:
            _substep_delay = promptmoo_config.defaults.substep_delay
        if output_dir is None:
            output_dir = (
                f"outputs/{self.class_name}_{dataset.dataset_name}"
                f"_{self.name}_{run_id}"
            )
        os.makedirs(output_dir, exist_ok=True)
        self._output_dir = output_dir
        if self.verbosity >= 1:
            print(f"Output directory: {output_dir}")

        run_config: Dict[str, Any] = self._build_run_config(
            initial_prompt=initial_prompt, start_step=start_step,
        )
        observer: ObservabilityManager = ObservabilityManager(
            output_dir=output_dir, verbosity=self.verbosity,
        )
        run_config["evaluation_settings"] = self._evaluation_settings(dataset)
        observer.log_config(run_config, resume=self._resume_record(resume_point))
        if resume_point is None or resume_point.initial_prompt_artifact is None:
            observer.save_prompt(initial_prompt, step=0)

        predictor: TaskPredictor = TaskPredictor.of(self.task_predictor["name"])
        loss_comp: LossComputer = LossComputer.of(self.loss_computer["name"])
        optimizer: EmoPromptOptimizer = PromptOptimizer.of(
            self.prompt_optimizer["name"],
        )

        train_data: pd.DataFrame = self._prepare_splits(dataset=dataset)
        self._train_rows = train_data
        observer.record_summary(key="validation_set", value=self._validation_set_record())
        self._input_col_labels = initial_prompt.input_col_labels
        self._task_output_specs = {
            task.task_name: dataset.task_output_specs[task.task_name]
            for task in self.tasks
            if task.task_name in dataset.task_output_specs
        }
        self._task_output_mappings = dict(getattr(dataset, "task_output_mappings", None) or {})

        self._task_demonstrations = []
        if resume_point is not None and start_step > 1:
            self._restore_population(resume_point=resume_point, step=start_step - 1)
        else:
            # --- Seed & evaluate the initial population once ---
            self._before_train(dataset=dataset, initial_prompt=initial_prompt)

            # Baseline population-state snapshot (before the evolution
            # loop starts): the seeded population, all fronts.
            self._record_pareto_front_snapshot(
                observer=observer,
                step=0,
                train_data=train_data,
                dataset=dataset,
            )

        # Held-out scoring is performed only through the standalone API.

        # --- Optimization loop: Steps 1..steps ---
        current_step: int = start_step
        try:
            for step in ProgressBar(
                list(range(start_step, self.steps + 1)),
                desc="EmoPrompt Progress",
                disable=self.verbosity == 0,
                style="notebook",
            ):
                current_step = step
                step_prefix: str = f"[Step {step}/{self.steps}]"
                if self.verbosity >= 2:
                    print(f"\n===== Step {step}/{self.steps} =====")
                observer.log_step_start(step)

                # Parent sampling needs at least 2 members.
                if len(self.population) < 2:
                    warnings.warn(
                        f"EmoPrompt: population has {len(self.population)} "
                        f"member(s); need >= 2 to sample parents. Stopping early.",
                        stacklevel=2,
                    )
                    break

                batch: Batch = self._sample_batch(
                    data=train_data, dataset=dataset, step=step,
                )
                self._record_batch(observer=observer, batch=batch)

                self._task_demonstrations = self._sample_task_demonstrations(
                    data=train_data,
                    dataset=dataset,
                    batch=batch,
                    step=step,
                )
                self._record_algorithm_context(observer=observer, step=step)

                if _substep_delay > 0:
                    time.sleep(_substep_delay)

                # ---- 1. Sample child specs (mutate vs combine) ----
                # The state computes the crowding distances and drives
                # its sampler; the sampler performs no population math.
                child_specs: List[EmoPromptChildSpec] = (
                    self._state.sample_children(
                        self._state.population, self._state.num_children,
                    )
                )

                # ---- 2. Generate each child via the optimizer LLM ----
                generated: List[Tuple[EmoPromptChildSpec, OptimizerResult]] = (
                    self._generate_children(
                        child_specs=child_specs,
                        optimizer=optimizer,
                    )
                )

                # ---- 3. Evaluate each generated child ----
                children: List[EmoPromptPopulationMember] = (
                    self._evaluate_children(
                        generated=generated,
                        batch=batch,
                        predictor=predictor,
                        loss_comp=loss_comp,
                        step=step,
                    )
                )
                self._last_children = children

                if len(children) == 0:
                    warnings.warn(
                        f"EmoPrompt: step {step} produced no valid children; "
                        f"population unchanged.",
                        stacklevel=2,
                    )

                # ---- 4. Merge children + truncate to population_size ----
                # advance pools parents + children, re-sorts into
                # fronts, recomputes crowding and truncates (NSGA-II).
                self._state.advance(children)
                self.population[:] = self._state.population

                self._record_algorithm_state(observer=observer)
                if self.verbosity >= 2:
                    print(
                        f"  [EmoPrompt] Population {len(self.population)}/"
                        f"{self.population_size}, pareto front "
                        f"{len(self.pareto_front)}"
                    )

                # ---- 4b. Population-state snapshot ----
                # One row per prompt evaluated at this step — the
                # post-selection population plus the generated
                # children, covering every front (rank 0, 1, ...).
                self._record_pareto_front_snapshot(
                    observer=observer,
                    step=step,
                    train_data=train_data,
                    dataset=dataset,
                )

                # ---- 5. Step ledger: one run_logs file with one row
                # per child ---- Each generated prompt gets one row of
                # step_NNNN.parquet, carrying the shared step page plus
                # that child's lineage (parents, decision, outcome).
                self._record_child_ledgers(
                    observer=observer,
                    step=step,
                    generated=generated,
                )

                # The step_NNNN.parquet (one row per child) has already
                # been written by _record_child_ledgers.  This call only
                # appends the steps_summary.jsonl entry and clears the
                # page.
                observer.log_step_end(step, write_step_parquet=False)

            manifest_path, final_paths = self._save_final_front(observer=observer, step=current_step)
            observer.finalize()
            if self.verbosity >= 1:
                print(f"\nTraining complete! Results saved to: {output_dir}")
            try:
                run_logs: pd.DataFrame = ObservabilityManager.read_run_logs(
                    output_dir,
                )
            except (IOError, FileNotFoundError, OSError) as e:
                raise IOError(
                    f"Failed to read run logs from {output_dir!r}:\n"
                    f"{format_exception_msg(e)}"
                ) from e
            # EmoPrompt's result is the pareto front itself — no single
            # final_prompt is returned.
            return {
                "run_id": run_id,
                "run_config": run_config,
                "output_dir": output_dir,
                "pareto_front": self.pareto_front,
                "pareto_front_artifact": manifest_path,
                "final_prompt_artifacts": final_paths,
                "run_logs": run_logs,
            }
        except Exception as e:
            observer.log_error(current_step, format_exception_msg(e))
            raise

    def _restore_population(self, *, resume_point: ResumePoint, step: int) -> None:
        """Rebuild the post-selection population of completed ``step`` from its snapshot.

        Surviving members keep their ids, cached train-set predictions,
        task-wise fitness and lineage, so no member is re-scored. The member
        id counter continues after the largest id recorded in the snapshot.
        """
        path: str = os.path.join(
            resume_point.output_dir, "pareto_fronts", f"pareto_front_{step}.parquet",
        )
        if not os.path.isfile(path):
            raise ValueError(
                f"Cannot resume {resume_point.output_dir}: population snapshot {path} is missing"
            )
        snapshot: pd.DataFrame = pd.read_parquet(path, engine="pyarrow")
        members: List[EmoPromptPopulationMember] = []
        for row in snapshot.to_dict(orient="records"):
            if not bool(row["survived"]):
                continue
            performance: Dict[str, Any] = plain(row["performance"])
            metadata: Dict[str, Any] = {
                key: int(value) if isinstance(value, float) and value.is_integer() else value
                for key, value in (plain(row["metadata"]) or {}).items()
                # Parquet structs fill keys missing from a row with nulls.
                if value is not None
            }
            members.append(EmoPromptPopulationMember(
                member_id=int(row["member_id"]),
                prompt_template=self._snapshot_prompt(resume_point=resume_point, row=row),
                predictions=[
                    {key: value for key, value in {
                        "sample_id": record.get("sample_id"),
                        "task_outputs": dict(record.get("prediction") or {}),
                        "prompt": record.get("prompt"),
                        "raw_response": record.get("raw_response"),
                        "parser_error": record.get("parser_error"),
                    }.items() if key != "parser_error" or value is not None}
                    for record in plain(row["train_records"]) or []
                ],
                performance_list=[
                    Metric.get_subclass(performance[task.task_name]["metric"])(
                        value=float(performance[task.task_name]["value"]),
                    )
                    for task in self.tasks
                ],
                metadata=metadata,
            ))
        if len(members) == 0:
            raise ValueError(f"Cannot resume {resume_point.output_dir}: {path} has no surviving members")
        self._next_member_id = int(snapshot["member_id"].max()) + 1
        self._last_children = []
        self._state = EmoPromptState(
            pop_size=self.population_size,
            num_children=self.num_candidates,
            sampler=self.sampler,
            reference_point=self.reference_point,
        )
        self._state.initialize_population(members)
        self._state._iteration = step
        self.population[:] = self._state.population
        if self.verbosity >= 1:
            print(
                f"[EmoPrompt] Restored {len(self.population)} population "
                f"member(s) from step {step}"
            )

    def _snapshot_prompt(self, *, resume_point: ResumePoint, row: Dict[str, Any]) -> PromptTemplate:
        """A snapshot row's prompt: its saved artifact, else rebuilt from system + instructions."""
        artifact: Any = row.get("prompt_artifact")
        if isinstance(artifact, str) and len(artifact) > 0:
            return resume_point.load_prompt(artifact)
        system: Dict[str, Any] = json.loads(row["system"]) if isinstance(row["system"], str) else plain(row["system"])
        instructions: Any = row["instructions"]
        instructions = json.loads(instructions) if isinstance(instructions, str) else plain(instructions)
        return PromptTemplate(**system, tasks=self.tasks, instruction=instructions)

    def _save_final_front(
        self, *, observer: ObservabilityManager, step: int,
    ) -> Tuple[str, List[str]]:
        """Persist the ordered final front, without scalar selection."""
        members: List[Dict[str, Any]] = []
        paths: List[str] = []
        for member in self.pareto_front:
            relative_path: str = observer.save_prompt(member.prompt_template, step=step, final=True)
            artifact_path: str = os.path.join(observer.output_dir, relative_path)
            artifact: Dict[str, Any] = read_saved_prompt(artifact_path)
            paths.append(artifact_path)
            members.append({
                "member_id": member.member_id,
                "prompt_id": artifact["prompt_id"],
                "prompt_artifact": relative_path,
                "prompt": artifact,
                "training_metrics": {
                    task.task_name: {
                        "metric": metric.name, "value": metric.value,
                        "direction": metric.optimization_direction,
                    }
                    for task, metric in zip(self.tasks, member.performance_list)
                },
                "metadata": member.metadata,
            })
        if len(members) == 0:
            raise ValueError("Cannot persist an empty EmoPrompt final front")
        manifest: Dict[str, Any] = {
            "algorithm": "EmoPrompt", "step": step,
            "selection": "final_rank_0_front", "members": members,
            "aggregation_policy": {
                "mode": self.aggregation_mode.value,
                "auto": "majority_vote_discrete_mean_continuous",
                "tie_break": "first_seen_in_front_order",
                "parse_failures": "exclude_from_sample_votes",
            },
        }
        path: str = os.path.join(observer.output_dir, PARETO_FRONT_FILE)
        # Plain JSON types (as the former JSON manifest stored) keep the YAML safe-loadable.
        manifest = json.loads(json.dumps(manifest, default=lambda value: getattr(value, "item", lambda: str(value))()))
        with open(path, "w", encoding="utf-8") as stream:
            stream.write(dump_yaml(manifest))
        with open(observer.summary_path, encoding="utf-8") as stream:
            summary: Dict[str, Any] = json.load(stream)
        summary["pareto_front_artifact"] = PARETO_FRONT_FILE
        with open(observer.summary_path, "w", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2, ensure_ascii=False)
        return path, paths

    # ------------------------------------------------------------------
    # Pareto-front ensemble evaluation
    # ------------------------------------------------------------------

    @validate
    def evaluate(
        self,
        dataset: Dataset,
        prompt: PromptTemplate,
        step: int,
    ) -> Dict[str, Any]:
        """Evaluate the rank-0 Pareto front as an ensemble on the test split.

        Overrides the base single-prompt evaluation: EmoPrompt always
        evaluates the current non-dominated set.  The prompt argument
        is accepted for API parity and ignored.

        Returns:
            Dict with prompt_predictions (one aggregated PredictionResult
            per test sample) and dataset_inputs.
        """
        return self._evaluate_pareto_front(dataset=dataset, step=step)

    def _evaluate_pareto_front(
        self,
        *,
        dataset: Dataset,
        step: int,
    ) -> Dict[str, Any]:
        """Evaluate the rank-0 Pareto front as an ensemble on the test split.

        Every front member predicts every test sample; per task the member
        predictions are aggregated per :attr:`aggregation_mode` (see
        :meth:`_aggregate_task_values`).  Members whose prediction for a
        sample failed to parse are excluded from that sample's
        aggregation. All test samples are evaluated in deterministic order.

        Returns:
            Dict with the base PromptAlgorithm.evaluate shape —
            prompt_predictions (one aggregated PredictionResult
            per test sample) and dataset_inputs — plus the extra keys
            consumed by :meth:`_record_evaluation`:

            - front — the evaluated EmoPromptPopulationMember
              list (in front order).
            - front_predictions — per-member per-sample
              PredictionResult lists, position-aligned with
              front.
        """
        test_data: pd.DataFrame = dataset.test()
        test_batch: Batch = self._sample_batch(
            data=test_data, dataset=dataset, step=step, full=True,
        )
        front: List[EmoPromptPopulationMember] = self.pareto_front
        if len(front) == 0:
            front = list(self.population)
        if len(front) == 0:
            return {
                "prompt_predictions": [],
                "dataset_inputs": test_batch.samples,
                "front": [],
                "front_predictions": [],
            }

        predictor: TaskPredictor = TaskPredictor.of(self.task_predictor["name"])
        context_kwargs: Dict[str, Any] = self._get_algorithm_context(
            step=step, batch=test_batch,
        )
        context_kwargs.pop("batch", None)

        if self.verbosity >= 2:
            print(
                f"  Evaluating pareto-front ensemble of {len(front)} "
                f"prompt(s) on {len(test_batch.samples)} samples..."
            )

        front_predictions: List[List[PredictionResult]] = [
            predictor.predict(
                test_batch,
                member.prompt_template,
                self.task_llm,
                verbosity=self.verbosity,
                **self._predictor_kwargs(prompt=member.prompt_template, dataset=dataset),
                **context_kwargs,
            )
            for member in front
        ]

        aggregated: List[PredictionResult] = self._aggregate_front_predictions(
            samples=test_batch.samples,
            front=front,
            front_predictions=front_predictions,
        )
        return {
            "prompt_predictions": aggregated,
            "dataset_inputs": test_batch.samples,
            "front": front,
            "front_predictions": front_predictions,
        }

    def _front_prompt_mapping(
        self,
        *,
        front: List[EmoPromptPopulationMember],
        front_predictions: List[List[PredictionResult]],
    ) -> Dict[str, str]:
        """Map front index (as string) -> that member's prompt text.

        The string keys match the ``IDX`` used in the
        ``pareto_front_evals/eval_step_<step>_prompt_<idx>.parquet``
        filenames.
        Prefers the prompt text the member was actually evaluated with
        (first non-empty ``pred.prompt`` of that member's predictions);
        falls back to the member's rendered instructions.
        """
        mapping: Dict[str, str] = {}
        for idx, member in enumerate(front):
            prompt_text: str = ""
            member_preds: List[PredictionResult] = (
                front_predictions[idx]
                if idx < len(front_predictions)
                else []
            )
            for pred in member_preds:
                if pred.prompt:
                    prompt_text = pred.prompt
                    break
            if prompt_text == "":
                prompt_text = member.prompt_template.render_instructions()
            mapping[str(idx)] = prompt_text
        return mapping

    def _aggregate_front_predictions(
        self,
        *,
        samples: List[DatasetSample],
        front: List[EmoPromptPopulationMember],
        front_predictions: List[List[PredictionResult]],
    ) -> List[PredictionResult]:
        """Combine one prediction list per front member into per-sample
        aggregated predictions.

        For each sample and each task, the valid member predictions (no
        parser_error, non-None value) are aggregated via
        :meth:`_aggregate_task_values`.  Samples where every member failed
        to parse get a parser_error marker instead.

        The ``prompt`` field of every aggregated result is the JSON
        string of the front's index -> prompt mapping (identical across
        samples); the indices there are the ones used in the
        ``pareto_front_evals/eval_step_<step>_prompt_<idx>.parquet``
        filenames.
        """
        per_member: List[Dict[str, PredictionResult]] = [
            {p.sample_id: p for p in preds} for preds in front_predictions
        ]
        front_prompt_mapping: str = json.dumps(
            self._front_prompt_mapping(
                front=front,
                front_predictions=front_predictions,
            ),
        )
        aggregated: List[PredictionResult] = []
        for sample in samples:
            task_outputs: Dict[str, Any] = {}
            for task in self.tasks:
                votes: List[Any] = []
                for member_preds in per_member:
                    pred: Optional[PredictionResult] = member_preds.get(
                        sample.sample_id,
                    )
                    if pred is None or pred.parser_error is not None:
                        # Parse failures are excluded from this sample's
                        # ensemble (their task_outputs are unreliable).
                        continue
                    value: Any = pred.task_outputs.get(task.task_name)
                    if value is None:
                        continue
                    votes.append(value)
                if len(votes) == 0:
                    # No member produced a valid output for this task.
                    continue
                task_outputs[task.task_name] = self._aggregate_task_values(
                    task.task_name, votes,
                )
            aggregated.append(
                PredictionResult(
                    sample_id=sample.sample_id,
                    prompt=front_prompt_mapping,
                    task_outputs=task_outputs,
                    raw_response="",
                    parser_error=(
                        "all pareto-front members failed to parse this sample"
                        if len(task_outputs) == 0
                        else None
                    ),
                )
            )
        return aggregated

    # ------------------------------------------------------------------
    # Eval logging (aggregate eval parquet + per-member pareto-front files)
    # ------------------------------------------------------------------

    def _record_evaluation(
        self,
        *,
        observer: ObservabilityManager,
        step: int,
        results: Dict[str, Any],
    ) -> None:
        """Record the aggregate ensemble eval plus one parquet per front member.

        The base implementation writes the aggregate
        eval_step_{step}.parquet (one row per test sample) and
        computes/records the ensemble metrics.  For EmoPrompt the prompt
        column is renamed to ``pareto-front`` and holds the JSON
        index -> prompt mapping of the evaluated front (the same mapping
        on every row).  This override additionally writes, for every
        evaluated front member,
        pareto_front_evals/eval_step_{step}_prompt_{idx}.parquet with
        that member's individual per-sample predictions and
        ground-truths (the ``prompt`` column there carries the member's
        actual prompt); ``idx`` matches the keys of the aggregate
        ``pareto-front`` mapping.
        """
        super()._record_evaluation(
            observer=observer,
            step=step,
            results=results,
            prompt_column_name="pareto-front",
        )
        front: List[EmoPromptPopulationMember] = results.get("front", [])
        front_predictions: List[List[PredictionResult]] = results.get(
            "front_predictions", [],
        )
        dataset_inputs: List[DatasetSample] = results["dataset_inputs"]
        for pareto_idx, member in enumerate(front):
            member_preds: List[PredictionResult] = (
                front_predictions[pareto_idx]
                if pareto_idx < len(front_predictions)
                else []
            )
            self._write_front_member_parquet(
                observer=observer,
                step=step,
                pareto_idx=pareto_idx,
                member=member,
                predictions=member_preds,
                dataset_inputs=dataset_inputs,
            )

    def _write_front_member_parquet(
        self,
        *,
        observer: ObservabilityManager,
        step: int,
        pareto_idx: int,
        member: EmoPromptPopulationMember,
        predictions: List[PredictionResult],
        dataset_inputs: List[DatasetSample],
    ) -> str:
        """Write one per-member eval parquet for the front member at
        pareto_idx.

        One row per test sample with the member's own predictions and the
        sample ground-truths; the prompt column carries the member's
        actual prompt (the aggregate eval_step_{step}.parquet instead
        holds the JSON index -> prompt mapping of the whole front in its
        ``pareto-front`` column; this file's pareto_idx matches that
        mapping's keys).

        Returns:
            Absolute path of the written
            pareto_front_evals/eval_step_{step}_prompt_{idx}.parquet file.
        """
        pred_map: Dict[str, PredictionResult] = {
            p.sample_id: p for p in predictions
        }
        rows: List[Dict[str, Any]] = []
        for sample in dataset_inputs:
            ground_truth_flat: Dict[str, Any] = {
                f"gt_{k}": v for k, v in sample.ground_truths.items()
            }
            pred_obj: Optional[PredictionResult] = pred_map.get(
                sample.sample_id,
            )
            if pred_obj is None:
                pred_flat: Dict[str, Any] = {}
                parser_error: Optional[str] = (
                    "no prediction from this member"
                )
                prompt: str = ""
                raw_response: str = ""
            else:
                pred_flat = {
                    f"pred_{k}": v for k, v in pred_obj.task_outputs.items()
                }
                parser_error = pred_obj.parser_error
                prompt = pred_obj.prompt
                raw_response = pred_obj.raw_response
            row: Dict[str, Any] = {
                "step": step,
                "sample_id": sample.sample_id,
                "member_id": member.member_id,
                "pareto_idx": pareto_idx,
                "prompt": prompt,
                "raw_response": raw_response,
                "parser_error": parser_error,
                "inputs": sample.inputs,
            }
            row.update(ground_truth_flat)
            row.update(pred_flat)
            rows.append(row)
        dataframe: pd.DataFrame = pd.DataFrame(rows)
        return observer.write_parquet(
            relative_path=(
                f"pareto_front_evals/eval_step_{step}_prompt_{pareto_idx}.parquet"
            ),
            dataframe=dataframe,
        )

    def _record_pareto_front_snapshot(
        self,
        *,
        observer: ObservabilityManager,
        step: int,
        train_data: Optional[pd.DataFrame] = None,
        dataset: Optional[Dataset] = None,
    ) -> str:
        """Write pareto_fronts/pareto_front_{step}.parquet: one row per
        prompt evaluated at the step.

        A snapshot of the NSGA-II population state: the post-selection
        population plus the step's generated children — one row per
        **unique** member id (step 0 = the seeded population only,
        before the evolution loop).  Ranks and crowding distances are
        recomputed over the pooled members with the same front
        machinery as :meth:`EmoPromptState.advance`, so every front is
        represented (rank 0 = Pareto front, rank 1, ...), including
        children that did not survive truncation.  A child that
        survived truncation is already in the population, so it
        appears exactly once, as a population row — member ids never
        repeat within a snapshot.  Each row holds:

        - ``rank`` — non-dominated front index of the member;
        - ``member_id``, ``crowding_distance`` (within its front);
        - ``source`` — lineage-derived: "child" only for prompts
          generated at this step (``metadata.source == "child"`` and
          ``metadata.step == step``); every seed and every child born
          at an earlier step is "population", including children that
          survived truncation and now persist as population members
          (their ``metadata.child_index`` still records their birth
          slot, but the row source reflects their current role);
        - ``survived`` — whether the member is in the post-selection
          population;
        - ``system`` — the input-system of the member's prompt: its
          skeleton, input column labels, and per-task output
          formats / label mappings (JSON);
        - ``prompt`` — rendered instruction text of the member (the
          system section of the LLM input);
        - ``instructions`` — JSON {task_name: instruction};
        - ``train_records`` — one JSON entry per training sample the
          member was evaluated on, in batch order: ``sample_id``,
          ``inputs``, ``prompt`` (the full LLM input for that sample —
          instruction + sample), ``prediction`` (per-task predicted
          values, train-set only), ``parser_error`` (when parsing
          failed), and ``ground_truths``;
        - ``performance`` — JSON {task_name: {"metric", "value"}}
          (one entry per task, in task order);
        - ``avg_performance`` — mean normalized score across tasks
          (= the member's fitness_score);
        - ``metadata`` — lineage (source, step, decision, parent_ids).

        Args:
            observer: Observability manager writing into the run dir.
            step: Evolution step (0 = seeded baseline).
            train_data: Full training DataFrame.  Each member's birth
                batch is reconstructed deterministically via
                :meth:`_sample_batch` so the member's cached
                train-set predictions can be joined with the exact
                samples (inputs, prompts, ground truths) they were
                evaluated on.  When None, ``train_records`` carries
                the member's predictions only.
            dataset: Dataset object (column info for batch sampling);
                required when ``train_data`` is given.

        Returns:
            Absolute path of the written
            pareto_fronts/pareto_front_{step}.parquet file.
        """
        children: List[EmoPromptPopulationMember] = list(
            self._last_children,
        )
        # One row per unique member: a child that survived truncation
        # is already in the post-selection population, so it must not
        # be listed again as a child (its member id would clash with
        # the population row, double-counting ``survived``).
        pool: List[EmoPromptPopulationMember] = list(self.population)
        pool_ids: Set[int] = {m.member_id for m in pool}
        for child in children:
            if child.member_id not in pool_ids:
                pool.append(child)
                pool_ids.add(child.member_id)
        ranks: List[int]
        crowding: List[Optional[float]]
        if self._state is not None and len(pool) > 0:
            # Recompute the NSGA-II fronts over the pool (the same
            # machinery as EmoPromptState.advance) so every member gets
            # its rank and crowding — including the children that did
            # not survive truncation (the state keeps only survivors).
            pool_ranks: List[int]
            pool_crowding: List[float]
            pool_ranks, pool_crowding = self._state.tournament_info(pool)
            ranks = pool_ranks
            crowding = list(pool_crowding)
        else:
            # No bookkeeping state (e.g. a caller that only seeded a
            # population): everything is reported on front 0.
            ranks = [0] * len(pool)
            crowding = [None] * len(pool)

        survived_ids = {m.member_id for m in self.population}

        # Reconstruct each member's birth batch on demand (batch draws
        # are deterministic per step via _sample_batch), so every
        # member's cached train-set predictions can be joined with the
        # exact samples they were evaluated on.
        batches_by_step: Dict[int, Batch] = {}
        if train_data is not None and dataset is not None:
            for birth_step in {self._member_birth_step(m) for m in pool}:
                try:
                    batches_by_step[birth_step] = self._sample_batch(
                        data=train_data, dataset=dataset, step=birth_step,
                    )
                except Exception:
                    # Batch reconstruction failure: degrade gracefully
                    # to predictions-only train records.
                    batches_by_step.clear()
                    break

        rows: List[Dict[str, Any]] = []
        for pool_idx, member in enumerate(pool):
            performance: Dict[str, Dict[str, Any]] = {}
            for task, metric in zip(self.tasks, member.performance_list):
                performance[task.task_name] = {
                    "metric": metric.name,
                    "value": metric.value,
                }
            birth_batch: Optional[Batch] = batches_by_step.get(
                self._member_birth_step(member),
            )
            member_metadata: Dict[str, Any] = member.metadata or {}
            # Lineage-aware source, order-independent: survivors are
            # population (seeds, older children persisting, and children
            # born this step that survived truncation — their
            # metadata.child_index still records their birth slot, but
            # the row reflects their current role); non-survivors in
            # the pool are exactly this step's generated children that
            # did not survive (survivors were deduped into the
            # population above, so pool order is irrelevant).
            # Falls back to the member's birth metadata when the
            # survival set is ambiguous (e.g. hand-built pools in
            # tests): a member stamped source="child" whose birth step
            # equals this snapshot step reads as "child".
            if member.member_id in survived_ids:
                row_source = "population"
            elif (member_metadata.get("source") == "child"):
                row_source = "child"
            else:
                row_source = "population"
            rows.append(
                {
                    "step": step,
                    "rank": ranks[pool_idx],
                    "member_id": member.member_id,
                    "crowding_distance": crowding[pool_idx],
                    "source": row_source,
                    "survived": member.member_id in survived_ids,
                    "system": json.dumps(
                        self._prompt_input_system(member.prompt_template),
                    ),
                    "prompt_artifact": observer.save_prompt(member.prompt_template, step=self._member_birth_step(member)),
                    "prompt": member.prompt_template.render_instructions(),
                    # JSON text: Parquet cannot store empty criteria structs.
                    "instructions": json.dumps(member.instructions, ensure_ascii=False),
                    "train_records": self._train_records_for_member(
                        member, batch=birth_batch,
                    ),
                    "performance": performance,
                    "avg_performance": member.fitness_score,
                    "metadata": member.metadata,
                }
            )
        dataframe: pd.DataFrame = pd.DataFrame(rows)
        return observer.write_parquet(
            relative_path=f"pareto_fronts/pareto_front_{step}.parquet",
            dataframe=dataframe,
        )

    @staticmethod
    def _member_birth_step(member: EmoPromptPopulationMember) -> int:
        """The step whose train batch evaluated *member*.

        Seeded members were evaluated at step 0; children at the step
        recorded in their metadata.
        """
        metadata: Dict[str, Any] = member.metadata or {}
        if metadata.get("source") == "initial_prompt" or "seed_index" in metadata:
            return 0
        try:
            return int(metadata.get("step", 0))
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _prompt_input_system(prompt_template: PromptTemplate) -> Dict[str, Any]:
        """The input-system of a prompt template (structure, not data).

        Skeleton, input column labels, and per-task output formats /
        label mappings — everything needed to reproduce how the
        template turns dataset samples into LLM inputs.
        """
        return {
            "prefix": prompt_template.prefix,
            "evaluation_directive": prompt_template.evaluation_directive,
            "skeleton": prompt_template.skeleton,
            "input_col_labels": dict(prompt_template.input_col_labels),
            "task_output_formats": dict(prompt_template.task_output_formats),
            "task_output_mappings": {
                task_name: dict(mapping)
                for task_name, mapping in prompt_template.task_output_mappings.items()
            },
        }

    def _train_records_for_member(
        self,
        member: EmoPromptPopulationMember,
        *,
        batch: Optional[Batch],
    ) -> List[Dict[str, Any]]:
        """Per-training-sample records for one member.

        Each entry joins the member's cached train-set prediction with
        the sample it was made on: inputs, the full rendered LLM input
        (instruction + sample), the predicted per-task values, and the
        ground truths.  When no batch is available, the records carry
        the member's predictions only (sample ids and task outputs).
        """
        predictions: List[Dict[str, Any]] = member.predictions or []
        if batch is None or len(batch.samples) == 0:
            return [
                {
                    "sample_id": pred.get("sample_id"),
                    "inputs": None,
                    "prompt": pred.get("prompt"),
                    "raw_response": pred.get("raw_response"),
                    "prediction": dict(pred.get("task_outputs") or {}),
                    "parser_error": pred.get("parser_error"),
                    "ground_truths": None,
                }
                for pred in predictions
            ]

        # Predictions come back in batch order; fall back to a
        # sample-id join when the lengths disagree.
        position_join: bool = len(predictions) == len(batch.samples)
        pred_by_sample_id: Dict[str, Dict[str, Any]] = (
            {}
            if position_join
            else {p.get("sample_id"): p for p in predictions}
        )
        records: List[Dict[str, Any]] = []
        for idx, sample in enumerate(batch.samples):
            pred: Optional[Dict[str, Any]] = (
                predictions[idx]
                if position_join and idx < len(predictions)
                else pred_by_sample_id.get(sample.sample_id)
            )
            records.append(
                {
                    "sample_id": sample.sample_id,
                    "inputs": dict(sample.inputs),
                    "prompt": pred.get("prompt") if pred is not None else None,
                    "raw_response": pred.get("raw_response") if pred is not None else None,
                    "prediction": (
                        dict(pred.get("task_outputs") or {}) if pred else None
                    ),
                    "parser_error": (
                        pred.get("parser_error") if pred else None
                    ),
                    "ground_truths": dict(sample.ground_truths),
                }
            )
        return records

    def _record_child_ledgers(
        self,
        *,
        observer: ObservabilityManager,
        step: int,
        generated: List[Tuple[EmoPromptChildSpec, OptimizerResult]],
    ) -> None:
        """Write run_logs/step_NNNN.parquet: one row per generated prompt.

        Called once per step, after environmental selection (so the
        step page already holds batch, algorithm_context,
        algorithm_state and internal selection scores). Each
        generated child becomes one row of the step's parquet file:
        the shared step page plus that child's lineage — decision
        (mutate/combine), parent ids and rendered parent prompts, the
        generated prompt, its member id, fitness, and whether it
        survived into the next population.

        ``child_index`` is the 1-based index of the prompt among this
        step's successfully generated children, matching the
        ``child_index`` metadata of the corresponding population
        member.

        Args:
            observer: The run's ObservabilityManager.
            step: Current optimization step.
            generated: (child_spec, new_prompt) pairs from
                :meth:`_generate_children`.
        """
        evaluated_by_index: Dict[int, EmoPromptPopulationMember] = {
            int(m.metadata.get("child_index", -1)): m
            for m in self._last_children
        }
        survived_ids = {m.member_id for m in self.population}
        child_rows: List[Dict[str, Any]] = []
        for child_i, (spec, result) in enumerate(generated, start=1):
            child_prompt: PromptTemplate = result.new_prompt
            member: Optional[EmoPromptPopulationMember] = (
                evaluated_by_index.get(child_i)
            )
            performance: Optional[List[Dict[str, Any]]] = None
            if member is not None:
                performance = [
                    {
                        "name": met.name,
                        "value": met.value,
                        "direction": met.optimization_direction,
                    }
                    for met in member.performance_list
                ]
            child_rows.append(
                {
                    "child_index": child_i,
                    "decision": spec["decision"],
                    "parent_ids": list(spec.get("parent_ids", [])),
                    "parent_prompts": [
                        parent.render_instructions()
                        for parent in spec["prompts"]
                    ],
                    "meta_prompt": result.meta_prompt,
                    "raw_response": result.raw_response,
                    **self._crossover_columns(result=result, observer=observer, step=step),
                    "child_prompt": child_prompt.render_instructions(),
                    "child_prompt_artifact": observer.save_prompt(child_prompt, step=step),
                    "member_id": (
                        member.member_id if member is not None else None
                    ),
                    "evaluated": member is not None,
                    "fitness_score": (
                        member.fitness_score if member is not None else None
                    ),
                    "performance": performance,
                    "survived": bool(
                        member is not None
                        and member.member_id in survived_ids
                    ),
                }
            )
        observer.log_children_end(step=step, child_rows=child_rows)

    @staticmethod
    def _crossover_columns(
        *, result: OptimizerResult, observer: ObservabilityManager, step: int,
    ) -> Dict[str, Any]:
        """Ledger columns for the mutation prompt used and, on the combine path, the crossover call.

        ``meta_prompt``/``raw_response`` hold the final mutation call; the
        crossover output (the prompt that was mutated) is saved as a prompt
        artifact too, so it can be evaluated by ID.
        """
        crossover: Optional[OptimizerResult] = getattr(result, "crossover", None)
        return {
            "mutation_prompt_index": getattr(result, "mutation_prompt_index", DEFAULT_MUTATION_PROMPT_INDEX),
            "crossover_meta_prompt": crossover.meta_prompt if crossover is not None else None,
            "crossover_raw_response": crossover.raw_response if crossover is not None else None,
            "crossover_prompt": (crossover.new_prompt.render_instructions()
                                 if crossover is not None else None),
            "crossover_prompt_artifact": (observer.save_prompt(crossover.new_prompt, step=step)
                                          if crossover is not None else None),
        }

    def _aggregate_task_values(
        self,
        task_name: str,
        values: List[Any],
    ) -> Any:
        """Aggregate the front members' predictions for one task.

        The rule is controlled by :attr:`aggregation_mode`:

        - ``"majority_vote"`` — modal value for every task; vote ties
          are broken **deterministically** (the label that first
          reached its tied maximum count in front order wins).
        - ``"mean"`` — arithmetic mean for every task (falls back to
          majority vote when the values are not numeric).
        - ``"auto"`` (default) — spec-driven: TaskOutputSpec.num_classes
          > 0 means discrete output (vote), == 0 means continuous
          output (mean).  When no spec is cached for the task, string
          values are voted on and numeric values are averaged.
        """
        if self.aggregation_mode == AggregationMode.MAJORITY_VOTE:
            return self._majority_vote(values)
        if self.aggregation_mode == AggregationMode.MEAN:
            return self._mean_of_values(values)

        spec: Optional[Any] = None
        if self._task_output_specs is not None:
            spec = self._task_output_specs.get(task_name)
        num_classes: int = spec.num_classes if spec is not None else -1

        if num_classes > 0:
            return self._majority_vote(values)
        if num_classes == 0:
            return self._mean_of_values(values)

        # Fallback: no spec cached — vote on non-numeric values, average
        # numeric values.
        if any(not isinstance(v, (int, float)) for v in values):
            return self._majority_vote(values)
        return self._mean_of_values(values)

    @staticmethod
    def _majority_vote(values: List[Any]) -> Any:
        """Deterministic majority vote (ties → first-seen value in list order)."""
        counts: Dict[str, int] = {}
        first_value: Dict[str, Any] = {}
        order: List[str] = []
        for v in values:
            key: str = repr(v)
            if key not in counts:
                counts[key] = 0
                first_value[key] = v
                order.append(key)
            counts[key] += 1
        best_key: str = max(order, key=lambda k: counts[k])
        return first_value[best_key]

    @staticmethod
    def _mean_of_values(values: List[Any]) -> float:
        """Arithmetic mean of numeric values; falls back to majority vote."""
        try:
            return float(sum(float(v) for v in values) / len(values))
        except (TypeError, ValueError):
            return EmoPrompt._majority_vote(values)

    # ------------------------------------------------------------------
    # ABC contract (EmoPrompt keeps its own loop; these satisfy the base)
    # ------------------------------------------------------------------

    def _get_algorithm_context(
        self, step: int, batch: Optional[Batch] = None
    ) -> Dict[str, Any]:
        """Build EmoPrompt-specific context for the pipeline components.

        Returns:
            Dict with keys: population, loss_functions,
            task_demonstrations.
        """
        loss_functions: Dict[str, Dict[str, Any]] = {}
        for task in self.tasks:
            config: Dict[str, Any] = {
                "metric": self._resolve_fitness_metric_name(task.task_name),
                "use_textual": False,
            }
            if (
                self._task_output_specs is not None
                and task.task_name in self._task_output_specs
            ):
                nc: int = self._task_output_specs[task.task_name].num_classes
                if nc > 0:
                    config["num_classes"] = nc
            config.update(self._empty_task_config(task_name=task.task_name))
            loss_functions[task.task_name] = config
        return {
            "population": self.population,
            "loss_functions": loss_functions,
        }

    def _update_state(self, *args: Any, **kwargs: Any) -> None:
        # Population state is updated inside train() directly.
        return None

    def _serialize_algorithm_context(self, *, step: int) -> Dict[str, Any]:
        """Serialize algorithm context for observability logging."""
        return {
            "step": step,
            "loss_functions": self._get_algorithm_context(step)["loss_functions"],
            "population_size": len(self.population),
            "target_population_size": self.population_size,
            "population_fitness": [m.fitness_score for m in self.population],
            "num_children": len(self._last_children),
        }

    def _serialize_algorithm_state(self) -> Dict[str, Any]:
        """Serialize algorithm state for observability logging."""
        return {
            "population_size": len(self.population),
            "target_population_size": self.population_size,
            "pareto_front_size": len(self.pareto_front),
            "population": [
                {
                    "member_id": m.member_id,
                    "instructions": m.instructions,
                    "fitness_score": m.fitness_score,
                    "performance_list": [
                        {
                            "name": met.name,
                            "value": met.value,
                            "direction": met.optimization_direction,
                        }
                        for met in m.performance_list
                    ],
                }
                for m in self.population
            ],
        }


class EmoPromptSingleRunContext(SingleRunContext):
    """Run context for an EmoPrompt run.

    Adds the EmoPrompt-specific artifact directories to the common run
    layout:

    - ``pareto_fronts_dir`` — ``pareto_fronts/pareto_front_<step>.parquet``
      population-state snapshots (one row per prompt evaluated at the
      step: post-selection population plus generated children).
    - ``pareto_front_evals_dir`` — ``pareto_front_evals/
      eval_step_<step>_prompt_<idx>.parquet`` per-member ensemble
      evaluation evidence.

    Initialize from the run's output directory::

        ctx = SingleRunContext.of("EmoPrompt", run_dir=..., dataset_config=...)
    """

    context_algo_name: ClassVar[str] = "EmoPrompt"

    #: Registry keys: morphic normalizes to "emoprompt" (so the legacy
    #: "emo_prompt" spelling also matches), "emopromptingleruncontext".
    aliases: ClassVar[Tuple[str, ...]] = ("EmoPrompt", "emo_prompt", "emoprompt")

    pareto_fronts_dir: str
    pareto_front_evals_dir: str

    @classmethod
    def pre_initialize(cls, data: dict) -> None:
        """Derive the EmoPrompt artifact directories from ``run_dir``.

        ``setdefault`` keeps values the caller passed explicitly.  The
        fields intentionally have no defaults: Morphic applies field
        defaults *before* ``pre_initialize`` runs, so a default would make
        this assignment a no-op.
        """
        data.setdefault(
            "pareto_fronts_dir",
            os.path.join(data["run_dir"], "pareto_fronts"),
        )
        data.setdefault(
            "pareto_front_evals_dir",
            os.path.join(data["run_dir"], "pareto_front_evals"),
        )

    @validate
    def evaluate_final_front(
        self, metrics: List[str], *, dataset: Optional[Dataset] = None,
        task_llm: Any = None, evaluation_data: Optional[pd.DataFrame] = None,
        verbosity: int = 1, model_config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Reload and evaluate the complete persisted final front.

        Args:
            metrics: Metric registry names to report for the ensemble.
            dataset: Optional dataset override; otherwise reconstruct the saved dataset.
            task_llm: Caller-owned pool, or None to construct and stop a saved model.
            model_config: Task model replacing the saved one when task_llm is None; the
                predictor is then derived from this model.
            evaluation_data: Shared, already sampled evaluation rows.
            verbosity: Prediction logging level.

        Returns:
            Ensemble and per-member metrics, plus their persisted evidence paths.

        Raises:
            ValueError: If the saved front or evaluation data is empty.
        """
        manifest: Dict[str, Any] = load_yaml(os.path.join(self.run_dir, PARETO_FRONT_FILE))
        with open(self.summary_path, encoding="utf-8") as stream:
            settings: Dict[str, Any] = json.load(stream)["config"]["evaluation_settings"]
        entries: List[Dict[str, Any]] = manifest["members"]
        if len(entries) == 0 or len(metrics) == 0:
            raise ValueError("Final front and evaluation metrics must be nonempty")
        metric_classes: Dict[str, type] = {name: Metric.get_subclass(name) for name in metrics}
        front: List[EmoPromptPopulationMember] = [
            EmoPromptPopulationMember(
                member_id=entry["member_id"],
                prompt_template=PromptTemplate.load_artifact(str(prompt_artifact_path(self.run_dir, entry["prompt_id"]))),
            )
            for entry in entries
        ]
        if dataset is None:
            dataset = DatasetConfig(**settings["dataset"]).build()
        data: pd.DataFrame = dataset.test() if evaluation_data is None else evaluation_data
        if data.empty:
            raise ValueError("Evaluation test split is empty")
        for member in front:
            if set(dataset.input_cols) != set(member.prompt_template.input_col_labels):
                raise ValueError("Saved front prompt inputs differ from evaluation dataset")
        samples: List[DatasetSample] = [
            DatasetSample(sample_id=str(index), inputs={col: row[col] for col in dataset.input_cols},
                          ground_truths={task.task_name: row[task.gt_col] for task in front[0].prompt_template.tasks})
            for index, row in data.reset_index(drop=True).iterrows()
        ]
        owned: bool = task_llm is None
        predictor_settings: Dict[str, Any] = settings["task_predictor"]
        if owned:
            task_llm = LLMConfig(**(model_config or settings["task_model"])).build()
            if model_config is not None:
                predictor_settings = {"name": resolve_task_predictor_name(task_llm=task_llm)}
        try:
            algorithm: EmoPrompt = EmoPrompt(
                name="saved-front", tasks=front[0].prompt_template.tasks,
                task_llm=task_llm, optimizer_llm=None, batch_size=len(samples), steps=0,
                task_predictor=predictor_settings,
                aggregation_mode=manifest["aggregation_policy"]["mode"], verbosity=verbosity,
            )
            algorithm._task_output_specs = dataset.task_output_specs
            predictor: TaskPredictor = TaskPredictor.of(predictor_settings["name"])
            batch: Batch = Batch(step=manifest["step"], samples=samples)
            predictions: List[List[PredictionResult]] = [
                predictor.predict(batch, member.prompt_template, task_llm, verbosity=verbosity,
                                  **algorithm._predictor_kwargs(prompt=member.prompt_template, dataset=dataset))
                for member in front
            ]
        finally:
            if owned:
                task_llm.stop()
        aggregated: List[PredictionResult] = algorithm._aggregate_front_predictions(
            samples=samples, front=front, front_predictions=predictions,
        )
        observer: ObservabilityManager = ObservabilityManager(output_dir=self.run_dir, verbosity=verbosity)
        algorithm._record_evaluation(observer=observer, step=manifest["step"], results={
            "prompt_predictions": aggregated, "dataset_inputs": samples,
            "front": front, "front_predictions": predictions,
        })
        path: str = os.path.join(self.run_dir, f"eval_step_{manifest['step']}.parquet")
        frame: pd.DataFrame = pd.read_parquet(path)
        member_paths: List[str] = [
            self.pareto_front_member_eval_path(manifest["step"], index)
            for index in range(len(front))
        ]
        scores: Dict[str, Dict[str, Any]] = self._score_front_evidence(
            frame=frame, path=path, tasks=algorithm.tasks,
            metric_classes=metric_classes, dataset=dataset,
        )
        member_metrics: List[Dict[str, Dict[str, Any]]] = [
            self._score_front_evidence(
                frame=pd.read_parquet(member_path), path=member_path,
                tasks=algorithm.tasks, metric_classes=metric_classes, dataset=dataset,
            )
            for member_path in member_paths
        ]
        return {"prompt_id": FINAL_FRONT, "metrics": scores, "path": path, "predictions": frame,
                "member_paths": member_paths, "member_metrics": member_metrics}

    def _score_front_evidence(
        self, *, frame: pd.DataFrame, path: str, tasks: List[Task],
        metric_classes: Dict[str, type], dataset: Dataset,
    ) -> Dict[str, Dict[str, Any]]:
        """Persist requested scores beside predictions, excluding parser failures."""
        scores: Dict[str, Dict[str, Any]] = {}
        valid_frame: pd.DataFrame = frame.loc[frame["parser_error"].isna()]
        for task in tasks:
            pairs: pd.DataFrame = valid_frame.reindex(
                columns=[f"gt_{task.task_name}", f"pred_{task.task_name}"]
            ).dropna()
            scores[task.task_name] = {}
            for name, metric in metric_classes.items():
                value: Optional[float] = metric.compute(
                    y_true=pairs.iloc[:, 0].tolist(), y_pred=pairs.iloc[:, 1].tolist(),
                    num_classes=dataset.task_output_specs[task.task_name].num_classes,
                ) if len(pairs) > 0 else None
                scores[task.task_name][name] = {
                    "value": value, "direction": metric.optimization_direction,
                    "valid_pairs": len(pairs),
                }
                frame[f"{task.task_name}_{name}"] = value
        frame.to_parquet(path, engine="pyarrow", index=False)
        return scores

    # ---------------------------------------------------------
    # EmoPrompt-specific artifact loading
    # ---------------------------------------------------------
    def pareto_front_path(self, step: int) -> str:
        """Absolute path of ``pareto_fronts/pareto_front_<step>.parquet``."""
        return os.path.join(self.pareto_fronts_dir, f"pareto_front_{step}.parquet")

    def pareto_front_member_eval_path(self, step: int, prompt_index: int) -> str:
        """Absolute path of
        ``pareto_front_evals/eval_step_<step>_prompt_<idx>.parquet``.

        ``prompt_index`` is the 1-based ``pareto_idx`` of the member
        within the evaluated pareto front.
        """
        return os.path.join(
            self.pareto_front_evals_dir,
            f"eval_step_{step}_prompt_{prompt_index}.parquet",
        )

    def load_child_data(
        self,
        step: int,
        child_index: int,
    ) -> Optional[pd.DataFrame]:
        """Load one generated child's row from ``run_logs/step_NNNN.parquet``.

        The step parquet holds one row per generated child; the
        returned DataFrame is the subset of rows whose ``child_index``
        column equals *child_index* (1-based generation index).

        Args:
            step: Optimization step number.
            child_index: 1-based index of the generated child prompt.

        Returns:
            The child's row as a single-row DataFrame (empty when the
            step file exists but has no such child), or ``None`` (with
            a printed message) when the step file does not exist.
        """
        step_df: Optional[pd.DataFrame] = self.load_step_data(step)
        if step_df is None:
            return None
        return step_df[step_df["child_index"] == child_index]

    def load_pareto_front_data(self, step: int) -> Optional[pd.DataFrame]:
        """Load the ``pareto_fronts/pareto_front_<step>.parquet`` snapshot.

        The returned DataFrame has one row per prompt evaluated at the
        step (post-selection population plus generated children), or
        ``None`` (with a printed message) when the file does not exist.
        """
        return self._load_parquet_or_report(self.pareto_front_path(step))

    def load_pareto_front_member_eval_data(
        self,
        step: int,
        prompt_index: int,
    ) -> Optional[pd.DataFrame]:
        """Load per-member evaluation evidence from
        ``pareto_front_evals/eval_step_<step>_prompt_<idx>.parquet``.

        The returned DataFrame has one row per test sample for the
        member whose 1-based ``pareto_idx`` is *prompt_index*, or ``None``
        (with a printed message) when the file does not exist.
        """
        return self._load_parquet_or_report(
            self.pareto_front_member_eval_path(step, prompt_index)
        )


# ---------------------------------------------------------------------------
# CLI config generator (CLI_DESIGN.md sec. 4.2.4)
# ---------------------------------------------------------------------------

from ..config_generator import (  # noqa: E402  (colocated config generator)
    COMMON_CONFIG_PARAMS,
    AlgorithmConfigGenerator,
    GeneratedConfig,
    RuntimeArgs,
    ConfigParam,
    RunContext,
)


class EmoPromptConfigGenerator(AlgorithmConfigGenerator):
    """Config generator for EmoPrompt (NSGA-II).

    Owns the ``algorithm:`` parameter block with the EmoPrompt paper
    defaults (population 5, 3 candidates per step, auto aggregation,
    BRIGHTER fitness defaults) and the constructor wiring: task and
    optimizer LLMs only — EmoPrompt forces loss/gradient LLMs to None.
    """

    algo_name: ClassVar[str] = "emoprompt"
    aliases: ClassVar[Tuple[str, ...]] = ("emoprompt",)
    algorithm_title = "EmoPrompt (NSGA-II)"
    description = "EmoPrompt multi-objective evolutionary prompt optimization (NSGA-II)."
    llm_roles: ClassVar[Tuple[str, ...]] = ("task", "optimizer")

    # Deterministic task predictions, creative optimizer rewrites.
    temperature_defaults = {
        "task": 0.0,
        "optimizer": 1.0,
        "gradient": 0.7,
        "loss": 0.7,
    }
    run_defaults = {
        "num_candidates": 3,
    }

    params: ClassVar[List[ConfigParam]] = COMMON_CONFIG_PARAMS + [
        ConfigParam(
            key="algorithm.population_size",
            type="int",
            default=5,
            comment="Target population size after each NSGA-II "
            "environmental selection (>= 2).",
        ),
        ConfigParam(
            key="algorithm.num_candidates",
            type="int",
            default=3,
            comment="Child prompts generated by the optimizer per step.",
        ),
        ConfigParam(
            key="algorithm.aggregation_mode",
            type="enum",
            default="auto",
            choices=["majority_vote", "mean", "auto"],
            comment="Pareto-front ensemble aggregation: auto "
            "(spec-driven), majority_vote, or mean for all tasks.",
        ),
        ConfigParam(
            key="algorithm.seed_population_size",
            type="int",
            default=None,
            comment="Seed prompts evaluated before step 1; null = "
            "population_size.",
        ),
        ConfigParam(
            key="algorithm.p_mutate",
            type="float",
            default=0.5,
            comment="Per-child probability of the mutation path "
            "(1 - p_mutate = crossover of two parents, then mutation).",
        ),
        ConfigParam(
            key="algorithm.reference_point",
            type="list[float]",
            default=None,
            comment="Hypervolume reference point, one value per task in "
            "task order (normalized, higher-is-better); null = zeros.",
        ),
        ConfigParam(
            key="algorithm.seed_population",
            type="any",
            default=None,
            comment="Explicit seed prompts as {task_name: instruction} "
            "maps; null = dataset seeds.",
        ),
        ConfigParam(
            key="algorithm.dataset_name",
            type="str",
            default="BRIGHTER",
            comment="Dataset registry name used for seed prompts and "
            "per-task fitness defaults.",
        ),
        ConfigParam(
            key="algorithm.fitness_metric_overrides",
            type="dict",
            default={},
            comment="Per-task fitness metric overrides "
            "{task_name: metric_name}; wins over task_losses and the "
            "dataset default.",
        ),
    ]

    def build_algorithm(
        self, config: Union[GeneratedConfig, RuntimeArgs], ctx: RunContext
    ) -> EmoPrompt:
        """Build an :class:`EmoPrompt` instance from the generated config.

        Args:
            config: The fully validated configuration model.
            ctx: Run context carrying resolved LLM configs and tasks.

        Returns:
            A configured :class:`EmoPrompt` instance ready for use.
        """
        algorithm = self.training_settings(config)
        kwargs: Dict[str, Any] = {
            "tasks": ctx.tasks,
            **self._training_kwargs(config, ctx).model_dump(exclude={"tasks"}),
            "task_llm": ctx.role("task"),
            "optimizer_llm": ctx.role("optimizer"),
            "task_losses": self._resolve_task_losses(config, ctx).losses,
            "population_size": self.training_value(algorithm, "population_size"),
            "num_candidates": self.training_value(algorithm, "num_candidates"),
            "sampler": EmoPromptSampler(p_mutate=self.training_value(algorithm, "p_mutate")),
            "reference_point": self.training_value(algorithm, "reference_point"),
            "aggregation_mode": self.training_value(algorithm, "aggregation_mode"),
            "dataset_name": (config.dataset.dataset.name if hasattr(config, "config") else self.training_value(algorithm, "dataset_name")),
            "fitness_metric_overrides": dict(
                self.training_value(algorithm, "fitness_metric_overrides")
            ),
        }
        if ctx.initial_prompts:
            kwargs["initial_prompts"] = list(ctx.initial_prompts)
        kwargs.update(self._temperature_kwargs(config, ("task", "optimizer")).model_dump(exclude_unset=True))
        return EmoPrompt(**kwargs)
