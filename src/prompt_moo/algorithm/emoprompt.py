"""EmoPrompt population member: data container for multi-objective
evolutionary prompt optimization.

Implements the population-member structure used by EmoPrompt
(Baumann & Kramer, "Evolutionary Multi-Objective Optimization of Large
Language Model Prompts for Balancing Sentiments", EvoApplications 2024,
doi:10.1007/978-3-031-56855-8_13).  Where ``EvoPromptPopulationMember``
caches only per-objective metric scores, an EmoPrompt member additionally
caches the **per-sample predictions** of its evaluation so later
evolutionary operators (selection, crossover, mutation) can inspect exactly
what the member predicted on the training sample without re-querying the
task LLM.

Module contents:
    EmoPromptPopulationMember — prompt candidate + per-sample predictions +
        task-wise fitness metrics.
    EmoPromptChildSpec — parent-selection outcome for one child, a plain
        dict (``"prompts"`` + ``"decision"``).
    EmoPromptSampler — samples 2 parent prompts per child and returns the
        mutate/combine decision.
    EmoPromptState — mutable NSGA-II bookkeeping: population, Pareto
        fronts, ranks, crowding distances, iteration counter.
"""

import random as _random
from typing import Any, Dict, List, Literal, Optional, Tuple, TypedDict

import numpy as np
from morphic import Typed
from pydantic import Field, PrivateAttr
from pymoo.indicators.hv import HV

from ..data_structures import PredictionResult
from ..prompt_template import PromptTemplate

__all__ = [
    "EmoPromptPopulationMember",
    "EmoPromptChildSpec",
    "EmoPromptSampler",
    "EmoPromptState",
]


class EmoPromptPopulationMember(Typed):
    """A single member of the EmoPrompt evolutionary population.

    Each member bundles everything the EmoPrompt evolutionary operators
    need about one prompt candidate:

    1. **Prompt** — the full ``PromptTemplate`` (frozen skeleton +
       per-task instructions).  The instruction for each task lives in
       ``prompt_template.instruction`` (a ``{task_name: instruction}``
       dict); use the :attr:`instructions` property for a plain copy.
       Members are immutable ``Typed`` models, so evolving a prompt means
       building a new member with a new template rather than mutating.

    2. **Predictions** — :attr:`predictions`, a ``List[Dict]`` with one
       entry per training sample::

           {"sample_id": <str>, "task_outputs": {task_name: prediction, ...}}

       (plus ``"parser_error"`` when parsing of that sample's LLM response
       failed).  Built from ``PredictionResult`` lists via
       :meth:`predictions_from_results`.  Cached so evolutionary operators
       can inspect a member's behaviour without re-querying the task LLM.

    3. **Task-wise fitness metrics** — :attr:`performance_list`, one
       ``Metric`` instance per task (e.g. ``Accuracy``, ``F1``, ``MAE``)
       in the same order as ``prompt_template.tasks``.  The scalar
       :attr:`fitness_score` aggregates them as the mean of
       ``Metric.normalized_score`` (higher is always better, regardless of
       each metric's ``optimization_direction``); the per-task metrics are
       preserved for multi-objective selection.

    Attributes:
        member_id: Unique identifier within the population.
        prompt_template: The full prompt (skeleton + per-task instructions).
        predictions: Per-sample prediction dicts (one per training sample).
        performance_list: Task-wise fitness ``Metric`` instances cached
            after evaluation.
        metadata: Optional arbitrary key-value data (e.g. step, parent ids).

    Private attrs
    -------------
    _fitness_score:
        The aggregate fitness (average of ``Metric.normalized_score``
        across ``performance_list``).  Higher is always better.
        Computed automatically by ``post_initialize``.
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
        """Pre-init hook (no longer mutates ``data``).

        ``_fitness_score`` is a ``PrivateAttr`` and must NOT appear in the
        data dict passed to ``__init__`` (the model is ``extra="forbid"``).
        It is computed after construction in :meth:`post_initialize`.
        """
        return

    def post_initialize(self) -> None:
        """Compute ``_fitness_score`` from ``performance_list``.

        Averages ``metric.normalized_score`` across all entries.  A
        missing or empty ``performance_list`` yields a fitness of 0.0.
        Uses ``object.__setattr__`` to bypass the frozen model when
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
        """Aggregate fitness (average of ``Metric.normalized_score``).

        Higher is always better — ``normalized_score`` is already oriented
        regardless of the metric's ``optimization_direction``.
        """
        return self._fitness_score

    @property
    def instructions(self) -> Dict[str, str]:
        """Convenience accessor: ``{task_name: instruction}`` from the template."""
        return dict(self.prompt_template.instruction)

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
        """``{task_name: raw fitness value}`` for every task in the template.

        Tasks without a cached metric map to ``None``.
        """
        return {
            task.task_name: self.get_task_fitness(task.task_name)
            for task in self.prompt_template.tasks
        }

    # ------------------------------------------------------------------
    # Task-wise accessors
    # ------------------------------------------------------------------

    def get_task_metric(self, task_name: str) -> Optional[Any]:
        """Return the fitness ``Metric`` cached for *task_name*.

        The cache is positional: ``performance_list[i]`` corresponds to
        ``prompt_template.tasks[i]`` (the algorithm builds
        ``performance_list`` by iterating its task list, which matches the
        template's task order).

        Args:
            task_name: Name of the task to look up.

        Returns:
            The ``Metric`` instance for the task, or ``None`` when the task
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
            The metric's raw ``value`` (e.g. accuracy in ``[0, 1]``, MAE in
            ``[0, inf)`` — orientation-agnostic), or ``None`` when no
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
        """Convert ``PredictionResult`` objects into the ``predictions`` format.

        Each ``PredictionResult`` becomes one dict::

            {
                "sample_id": <str>,
                "task_outputs": {task_name: predicted_value, ...},
                # included only when parsing of the response failed:
                "parser_error": <str>,
            }

        Args:
            prediction_results: Results returned by ``TaskPredictor.predict``
                for one evaluation pass over the training sample.

        Returns:
            List of per-sample prediction dicts (same order as the input).
        """
        entries: List[Dict[str, Any]] = []
        for result in prediction_results:
            entry: Dict[str, Any] = {
                "sample_id": result.sample_id,
                "task_outputs": dict(result.task_outputs),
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

    A plain dict with exactly two keys:

    - ``"prompts"`` — the sampled parent ``PromptTemplate``(s): **1**
      prompt when ``"decision"`` is ``"mutate"``, **2** when it is
      ``"combine"``.
    - ``"decision"`` — ``"mutate"`` (single parent: the one with the
      higher hypervolume contribution) or ``"combine"`` (both parents'
      prompt-instructions are to be combined).
    """

    prompts: List[PromptTemplate]
    decision: Literal["mutate", "combine"]


# ---------------------------------------------------------------------------
# Pareto helpers (all objectives maximized)
# ---------------------------------------------------------------------------


def _objective_matrix(
    population: List[EmoPromptPopulationMember],
) -> Tuple[List[int], np.ndarray]:
    """Objective matrix from members' cached fitness metrics.

    Row *j* of the returned matrix is the ``Metric.normalized_score``
    vector (higher is always better) of ``population[metric_indices[j]]``.
    Members without cached metrics are skipped.

    Returns:
        ``(metric_indices, X)`` where ``X`` has shape
        ``(n_metric_members, n_objectives)`` and is empty when no member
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
    """Fast non-dominated sort of *X* (rows, all objectives maximized).

    Returns:
        List of fronts; each front is a list of row indices, ordered from
        the Pareto front (rank 0) down to the most-dominated members.
    """
    n: int = X.shape[0]
    dominated_by_count: List[int] = [0] * n
    dominates: List[List[int]] = [[] for _ in range(n)]
    first_front: List[int] = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if _dominates(X[i], X[j]):
                dominates[i].append(j)
            elif _dominates(X[j], X[i]):
                dominated_by_count[i] += 1
        if dominated_by_count[i] == 0:
            first_front.append(i)

    fronts: List[List[int]] = []
    current: List[int] = first_front
    while current:
        fronts.append(current)
        next_front: List[int] = []
        for i in current:
            for j in dominates[i]:
                dominated_by_count[j] -= 1
                if dominated_by_count[j] == 0:
                    next_front.append(j)
        current = next_front
    return fronts


# ---------------------------------------------------------------------------
# EmoPrompt Sampler (NSGA-II configuration)
# ---------------------------------------------------------------------------


class EmoPromptSampler(Typed):
    """NSGA-II / MOEA/D-DE sampling for EmoPrompt (hypervolume tournaments).

    Stateless, like ``EvoPromptSampler`` — carries **no population**; the
    caller passes the population list to each method.

    Two strategies are defined following the EmoPrompt paper
    (Baumann & Kramer, 2024).  **Only ``"nsga2"`` is implemented**;
    ``"moead"`` raises ``NotImplementedError``.

    **Child generation** (:meth:`sample_children`) — at each step,
    ``num_children`` children are generated.  For each child:

    1. Draw 2 distinct parents uniformly at random from the population.
    2. With probability ``p_mutate`` take the **mutation** path: keep only
       the parent with the higher hypervolume contribution (see
       :meth:`hypervolume_contributions`) and discard the other.  The
       result is ``{"prompts": [winner_prompt], "decision": "mutate"}``.
    3. With probability ``p_combine = 1 - p_mutate`` take the **combine**
       path: keep both parents so the optimizer LLM can combine their
       prompt-instructions.  The result is
       ``{"prompts": [prompt_1, prompt_2], "decision": "combine"}``.

    **Survival selection** (:meth:`select_survivors`) — after the children
    are evaluated on the training set, the combined pool (population +
    children) is reduced to the top ``n`` via NSGA-II environmental
    selection where the crowding distance of standard NSGA-II is replaced
    by the **hypervolume contribution**: whole non-dominated fronts are
    admitted in rank order, and the critical (partially-admitted) front is
    trimmed by hypervolume contribution (descending).

    **Hypervolume convention** — each member's objective vector is its
    ``Metric.normalized_score`` list (higher is always better — maximize
    orientation).  The indicator is evaluated on negated vectors
    (``HV_min(-X, -ref) == HV_max(X, ref)``).  The reference point
    defaults to the population nadir minus a small margin, which keeps
    contributions meaningful within a step; pass a fixed
    ``reference_point`` (theoretical worst-case per task) to make
    hypervolume values comparable **across** steps.

    Attributes:
        strategy: ``"nsga2"`` (implemented) or ``"moead"`` (not yet).
        p_mutate: Probability of the mutation path for each child.
            ``p_combine = 1 - p_mutate``.
        reference_point: Optional fixed reference point (max orientation,
            one value per task).  Defaults to the population-relative
            nadir.
    """

    strategy: Literal["nsga2", "moead"] = "nsga2"
    p_mutate: float = Field(default=0.5, ge=0.0, le=1.0)
    reference_point: Optional[List[float]] = None

    @property
    def p_combine(self) -> float:
        """Probability of the combine path (``1 - p_mutate``)."""
        return 1.0 - self.p_mutate

    def _check_strategy(self) -> None:
        """Raise unless the implemented ``"nsga2"`` strategy is selected."""
        if self.strategy != "nsga2":
            raise NotImplementedError(
                f"EmoPromptSampler: strategy={self.strategy!r} is not "
                f"implemented yet; only 'nsga2' is supported."
            )

    # ------------------------------------------------------------------
    # Hypervolume (all objectives maximized)
    # ------------------------------------------------------------------

    def _resolve_reference_point(self, X: np.ndarray) -> np.ndarray:
        """Reference point for the hypervolume indicator (max orientation)."""
        if self.reference_point is not None:
            ref = np.asarray(self.reference_point, dtype=float)
            if ref.shape != (X.shape[1],):
                raise ValueError(
                    "EmoPromptSampler: reference_point has length "
                    f"{len(ref)}, expected {X.shape[1]} (one value per task)."
                )
            return ref
        return X.min(axis=0) - 1e-6

    @staticmethod
    def _hv(X: np.ndarray, ref: np.ndarray) -> float:
        """Hypervolume of *X* against *ref* (pymoo min-convention via negation).

        ``HV_min(-X, -ref) == HV_max(X, ref)``: points are clipped to the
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

        All objectives are maximized (``Metric.normalized_score``); the
        reference point is :attr:`reference_point` when set, otherwise the
        population nadir minus a small margin.  Returns ``0.0`` when the
        population is empty or no member has cached metrics.
        """
        self._check_strategy()
        _, X = _objective_matrix(population)
        if X.shape[0] == 0:
            return 0.0
        return self._hv(X, self._resolve_reference_point(X))

    def hypervolume_contributions(
        self,
        population: List[EmoPromptPopulationMember],
    ) -> List[float]:
        """Per-member hypervolume contribution ``HV(P) - HV(P \\ {i})``.

        Contribution measures how much of the dominated hypervolume is lost
        when member *i* is removed from the population — the crowding
        criterion EmoPrompt's NSGA-II uses in place of the standard
        crowding distance.  Members without cached fitness metrics get
        contribution ``0.0``.
        """
        self._check_strategy()
        contributions: List[float] = [0.0] * len(population)
        indices, X = _objective_matrix(population)
        if X.shape[0] == 0:
            return contributions
        ref = self._resolve_reference_point(X)
        total: float = self._hv(X, ref)
        for j, i in enumerate(indices):
            mask = np.ones(X.shape[0], dtype=bool)
            mask[j] = False
            contributions[i] = total - self._hv(X[mask], ref)
        return contributions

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
            List of *n* distinct ``EmoPromptPopulationMember`` instances.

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
    ) -> EmoPromptChildSpec:
        """Sample the 2 parents for one child and decide mutate vs combine.

        Draws 2 distinct parents uniformly at random:

        - **Mutate** (probability :attr:`p_mutate`): the parent with the
          higher hypervolume contribution wins (ties broken uniformly at
          random) — one prompt is returned.
        - **Combine** (probability :attr:`p_combine`): both parents'
          prompts are returned.

        Returns:
            ``{"prompts": [PromptTemplate], "decision": "mutate"}`` or
            ``{"prompts": [PromptTemplate, PromptTemplate], "decision":
            "combine"}``.

        Raises:
            ValueError: If the population has fewer than 2 members.
        """
        self._check_strategy()
        return self._sample_for_child(
            population,
            self.hypervolume_contributions(population),
        )

    def sample_children(
        self,
        population: List[EmoPromptPopulationMember],
        num_children: int,
    ) -> List[EmoPromptChildSpec]:
        """Sample ``num_children`` child specs (one dict per child).

        Hypervolume contributions are computed once for the whole call,
        so sampling *k* children costs one indicator pass plus *k* draws.

        Raises:
            ValueError: If the population has fewer than 2 members.
        """
        self._check_strategy()
        contributions = self.hypervolume_contributions(population)
        return [
            self._sample_for_child(population, contributions)
            for _ in range(num_children)
        ]

    def _sample_for_child(
        self,
        population: List[EmoPromptPopulationMember],
        contributions: List[float],
    ) -> EmoPromptChildSpec:
        if len(population) < 2:
            raise ValueError(
                f"EmoPromptSampler: need 2 parents but population has only "
                f"{len(population)} member(s)."
            )
        indices: List[int] = _random.sample(range(len(population)), 2)
        if _random.random() < self.p_mutate:
            best: float = max(contributions[i] for i in indices)
            tied: List[int] = [
                i for i in indices if contributions[i] == best
            ]
            winner: int = _random.choice(tied)
            return EmoPromptChildSpec(
                prompts=[population[winner].prompt_template],
                decision="mutate",
            )
        return EmoPromptChildSpec(
            prompts=[population[i].prompt_template for i in indices],
            decision="combine",
        )

    # ------------------------------------------------------------------
    # NSGA-II environmental selection
    # ------------------------------------------------------------------

    def select_survivors(
        self,
        population: List[EmoPromptPopulationMember],
        n: int,
    ) -> List[EmoPromptPopulationMember]:
        """Reduce the combined pool to the top-*n* members (NSGA-II).

        Environmental selection as in EmoPrompt's NSGA-II: non-dominated
        sorting admits whole fronts in rank order; the critical front (the
        first that does not fit entirely) is trimmed by hypervolume
        contribution (descending), replacing the crowding distance of
        standard NSGA-II.

        Members without cached fitness metrics are treated as worst: they
        only survive if slots remain after all non-dominated fronts.

        Args:
            population: Combined pool (current population + evaluated
                children).
            n: Number of survivors (typically ``len(population)``).

        Returns:
            The surviving ``n`` members in admission order.
        """
        self._check_strategy()
        if n >= len(population):
            return list(population)
        contributions = self.hypervolume_contributions(population)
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
                key=lambda j: contributions[indices[j]],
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


# ---------------------------------------------------------------------------
# EmoPrompt state (NSGA-II bookkeeping)
# ---------------------------------------------------------------------------


class EmoPromptState(Typed):
    """Maintains the state of the NSGA-II algorithm for EmoPrompt.

    Direct analogue of the numeric ``NSGA2`` reference implementation: the
    population of ``EmoPromptPopulationMember`` replaces the
    ``{'position', 'cost', 'rank', 'crowding_distance'}`` individuals, and
    the state carries exactly the bookkeeping the reference loop mutates —
    current population, Pareto fronts (``F``), ranks, crowding distances,
    and the iteration counter.  The reference's numerical
    crossover/mutation operators are replaced by LLM prompt generation
    driven by the co-located :attr:`sampler`.

    All objectives are **maximized** (``Metric.normalized_score``), so
    dominance is ``>=``/``>`` — the mirror image of the reference's
    ``<=``/``<`` cost minimization.

    Population members are immutable, so the reference's in-place
    ``pop[i]['rank'] = ...`` updates become position-aligned lists
    (:attr:`ranks`, :attr:`crowding_distances`) and :attr:`fronts` holds
    **indices** into :attr:`population`, exactly like the reference ``F``.

    Attributes:
        max_iter: Maximum number of NSGA-II iterations (reference
            ``max_iter``).
        pop_size: Target population size — the size the population is
            truncated back to after each generation (reference
            ``pop_size``).
        p_crossover: Fraction of the population generated as crossover
            children (reference ``p_crossover``).
        p_mutation: Fraction of the population generated as mutation
            children (reference ``p_mutation``).
        sampler: ``EmoPromptSampler`` used to sample the 2 parent prompts
            and the mutate/combine decision for each child.
    """

    # ------------------------------------------------------------------
    # Configuration (reference NSGA2 constructor)
    # ------------------------------------------------------------------

    max_iter: int = Field(default=100, ge=0)
    pop_size: int = Field(default=20, ge=1)
    p_crossover: float = Field(default=0.7, ge=0.0, le=1.0)
    p_mutation: float = Field(default=0.2, ge=0.0, le=1.0)
    sampler: EmoPromptSampler = Field(default_factory=EmoPromptSampler)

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
        """Pareto fronts as index lists into :attr:`population` (``F``)."""
        return self._fronts

    @property
    def front_members(self) -> List[List[EmoPromptPopulationMember]]:
        """Pareto fronts as member lists (convenience view of ``F``)."""
        return [
            [self._population[i] for i in front] for front in self._fronts
        ]

    @property
    def ranks(self) -> List[int]:
        """Front rank per population index (position-aligned)."""
        return self._ranks

    @property
    def crowding_distances(self) -> List[float]:
        """Crowding distance per population index (position-aligned)."""
        return self._crowding

    @property
    def pareto_front(self) -> List[EmoPromptPopulationMember]:
        """Members on the first (rank-0) Pareto front."""
        if len(self._fronts) == 0:
            return []
        return [self._population[i] for i in self._fronts[0]]

    @property
    def n_crossover(self) -> int:
        """Number of crossover (combine) children per iteration.

        Reference formula: ``2 * int(p_crossover * pop_size / 2)``
        (always even).
        """
        return 2 * int(self.p_crossover * self.pop_size / 2)

    @property
    def n_mutation(self) -> int:
        """Number of mutation children per iteration.

        Reference formula: ``int(p_mutation * pop_size)``.
        """
        return int(self.p_mutation * self.pop_size)

    @property
    def num_children(self) -> int:
        """Total children generated per iteration (``n_crossover +
        n_mutation``)."""
        return self.n_crossover + self.n_mutation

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
            population: Evaluated ``EmoPromptPopulationMember`` list.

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

        Reference ``non_dominated_sorting`` with dominance flipped for
        maximized objectives.  Members without cached fitness metrics are
        ranked behind every real front (a trailing synthetic front).

        Returns:
            ``self.fronts`` — index lists into :attr:`population`.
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

        For each front and each objective: sort the front's members on
        that objective, give the two boundary members ``inf``, and give
        interior member *i* the neighbor-distance
        ``(next - prev) / (max - min)``; the crowding distance is the sum
        over objectives.  The formula is direction-agnostic, so it applies
        unchanged to maximized objectives.  A single-member front gets
        ``inf`` (both boundary slots fall on the same member), and
        members without cached metrics get ``0.0``.

        Defensive divergence from the reference: when a front's objective
        range is zero, interior members get ``0.0`` instead of ``nan``.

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
        for front in self._fronts:
            metric_rows: List[int] = [row_of[i] for i in front if i in row_of]
            if len(metric_rows) == 0:
                continue
            costs: np.ndarray = X[metric_rows]
            m: int = costs.shape[0]
            n_obj: int = costs.shape[1]
            d: np.ndarray = np.zeros((m, n_obj))
            for j in range(n_obj):
                idx: np.ndarray = np.argsort(costs[:, j])
                d[idx[0], j] = np.inf
                d[idx[-1], j] = np.inf
                span: float = float(costs[idx[-1], j] - costs[idx[0], j])
                for local_i in range(1, m - 1):
                    if span == 0.0:
                        d[idx[local_i], j] = 0.0
                        continue
                    d[idx[local_i], j] = (
                        costs[idx[local_i + 1], j] - costs[idx[local_i - 1], j]
                    ) / span
            for local_i in range(m):
                self._crowding[front[local_i]] = float(d[local_i, :].sum())
        return self._population

    def sort_population(self) -> List[EmoPromptPopulationMember]:
        """Sort the population by rank (asc) then crowding distance (desc).

        Mirrors the reference ``sort_population``: reorders
        :attr:`population`, ``ranks``, and ``crowding_distances``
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
        """Truncate the sorted population to ``pop_size``.

        Reference ``truncate_population``: slice the sorted population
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
    # NSGA-II generation step (reference main loop, one iteration)
    # ------------------------------------------------------------------

    def advance(
        self,
        children: List[EmoPromptPopulationMember],
    ) -> List[EmoPromptPopulationMember]:
        """Merge evaluated children into the population and advance one
        NSGA-II generation.

        Mirrors the reference main-loop block::

            pop = pop + popc + popm
            pop, F = non_dominated_sorting(pop)
            pop = calc_crowding_distance(pop, F)
            pop, F = sort_population(pop)
            pop, F = truncate_population(pop, F)

        Args:
            children: The evaluated children of this generation (sampled
                via ``self.sampler.sample_children`` and generated by the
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
