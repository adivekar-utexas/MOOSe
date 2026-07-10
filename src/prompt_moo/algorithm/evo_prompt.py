"""EvoPrompt algorithm: evolutionary prompt optimization.

Implements EvoPrompt (Guo et al., ICLR 2024, https://arxiv.org/abs/2309.08532)
which uses LLM-based crossover and mutation operators within classical
evolutionary strategies to optimize prompts.

Two evolutionary strategies are supported:

**Genetic Algorithm (GA).**
  Selection uses roulette wheel sampling with probability proportional to
  fitness.  Crossover asks the LLM to combine two parent prompts.  Mutation
  asks the LLM to introduce a random variation.  The population is merged
  (old + new) and the top-*N* by fitness survive.

**Differential Evolution (DE).**
  The standard DE formula *v = P_base + F·(P_r1 − P_r2)* is adapted to
  natural language through a four-step LLM process:

  1. Select two random prompts *P_r1*, *P_r2*.  Ask the LLM: "What are the
     *different parts* between these two prompts?"  (Analog of *P_r1 − P_r2*.)
  2. Ask the LLM: "Mutate these differences."  (Analog of scaling factor *F*.)
  3. Select a base prompt *P_base*.  Ask the LLM: "Incorporate these mutated
     differences into the base prompt."  (Analog of *P_base + v*.)
  4. Crossover between the original and generated prompt.

  DE uses strict 1-to-1 replacement: offspring replaces parent only if it
  scores higher.

Module contents:
    EvoPromptPopulationMember — prompt candidate + fitness score + per-objective
        performance cache (modelled after GEPANode).
    DETriplet — three distinct population members for a DE mutation step.
    EvoPromptSampler — selection operators (roulette wheel for GA, uniform for DE).
    EvoPrompt — main algorithm class.
    EvoPromptOptimizer — LLM-based crossover/mutation optimizer.
    EvoPromptGradientComputer — deterministic score summary (no LLM).
"""

import math
import random as _random
import warnings
from typing import (
    Any,
    ClassVar,
    Dict,
    List,
    Literal,
    Optional,
    Tuple,
    Union,
)

from morphic import Typed, validate
from pydantic import Field, PrivateAttr

from ..data_structures import (
    Batch,
    DatasetSample,
    NumericFeedback,
    PredictionResult,
    Task,
    TextGradient,
    TextualFeedback,
    DETriplet,
    EvoPromptPopulationMember
)
from ..config import promptmoo_config
from ..gradient_computer import GradientComputer
from ..llm_utils import apply_prompt_suffix
from ..metrics import Metric
from ..prompt_algorithm import PromptAlgorithm
from ..prompt_optimizer import PromptOptimizer
from ..prompt_template import PromptTemplate
from ..prompt_trajectory import (
    PromptTrajectory,
    TrajectoryElement,
)
from ..types import extract_instructions_json

# ---------------------------------------------------------------------
# Selection / Sampling
# ---------------------------------------------------------------------


class EvoPromptSampler(Typed):
    """Samples and manages the top-K population for EvoPrompt.

    At any time the sampler keeps at most *K* members — the top-K most
    fit prompts.  *K* is set from the length of the user's initial
    ``List[PromptTemplate]`` and never changes.

    Two selection strategies:

    **GA — roulette wheel.**  Selection probability is proportional to
    fitness via softmax.  Members with higher ``fitness_score`` are more
    likely to be chosen as parents for crossover and mutation.  The
    ``temperature`` parameter controls exploration vs exploitation.

    **DE — uniform random.**  All eligible members have equal probability,
    matching the standard DE formula where ``P_{r1}`` and ``P_{r2}`` are
    drawn uniformly at random.

    Attributes:
        strategy: ``"ga"`` for roulette wheel or ``"de"`` for uniform random.
        capacity: Maximum number of members (K).  Derived from the length
            of the user's initial prompt list.
        population: Current top-K evaluated prompt candidates.
        temperature: Softmax temperature for GA selection (ignored for DE).
    """

    strategy: Literal["ga", "de"]
    capacity: int
    population: List[EvoPromptPopulationMember] = Field(default_factory=list)
    temperature: float = 1.0

    # ------------------------------------------------------------------
    # Population management
    # ------------------------------------------------------------------

    def add_or_replace(self, member: EvoPromptPopulationMember) -> bool:
        """Add *member* to the population, enforcing the top-K cap.

        If the population has fewer than ``capacity`` members, the member
        is added unconditionally.  Otherwise the weakest member (lowest
        ``fitness_score``) is replaced *only if* the new member is fitter.

        Returns:
            ``True`` if the member was admitted (added or replaced a weaker
            member), ``False`` if it was discarded.
        """
        if len(self.population) < self.capacity:
            self.population.append(member)
            return True

        # Find weakest
        weakest_idx = min(
            range(len(self.population)),
            key=lambda i: self.population[i].fitness_score,
        )
        if member.fitness_score > self.population[weakest_idx].fitness_score:
            self.population[weakest_idx] = member
            return True
        return False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def sample_parents(
        self,
        n: int = 2,
        *,
        exclude: Optional[int] = None,
    ) -> List[EvoPromptPopulationMember]:
        """Sample *n* distinct parents from the population.

        Delegates to the strategy-specific private method.

        Args:
            n: Number of parents to select.
            exclude: Optional index to exclude (e.g. the base prompt in DE
                so it is not also selected as ``P_r1`` or ``P_r2``).

        Returns:
            List of *n* distinct ``EvoPromptPopulationMember`` instances.

        Raises:
            ValueError: If the eligible population is smaller than *n*.
        """
        eligible: int = len(self.population) - (1 if exclude is not None else 0)
        if eligible < n:
            raise ValueError(
                f"EvoPromptSampler.sample_parents: need {n} parents but only "
                f"{eligible} eligible member(s) in population of size "
                f"{len(self.population)} (excluding index {exclude})."
            )

        if self.strategy == "ga":
            indices: List[int] = self._roulette_wheel_indices(n, exclude=exclude)
        elif self.strategy == "de":
            indices = self._uniform_random_indices(n, exclude=exclude)
        else:
            raise ValueError(
                f"EvoPromptSampler: unknown strategy {self.strategy!r}. "
                f"Must be 'ga' or 'de'."
            )

        return [self.population[i] for i in indices]

    def sample_de_triplet(self) -> DETriplet:
        """Sample three distinct members for a DE mutation step.

        Draws three unique indices uniformly at random, then assigns the
        first as *base* (``P_base``), the second as ``P_r1``, and the third
        as ``P_r2``.

        Returns:
            ``DETriplet`` with ``base_idx``, ``r1_idx``, ``r2_idx`` and
            the corresponding ``EvoPromptPopulationMember`` references.

        Raises:
            ValueError: If the population has fewer than 3 members.
        """
        if len(self.population) < 3:
            raise ValueError(
                f"EvoPromptSampler.sample_de_triplet: DE requires at least 3 "
                f"population members, got {len(self.population)}."
            )

        indices: List[int] = _random.sample(range(len(self.population)), 3)
        return DETriplet(
            base_idx=indices[0],
            r1_idx=indices[1],
            r2_idx=indices[2],
            base=self.population[indices[0]],
            r1=self.population[indices[1]],
            r2=self.population[indices[2]],
        )

    def fitness_ranking(self) -> List[int]:
        """Return population indices sorted by descending fitness.

        Useful for GA's survival selection (merge old + new, keep top-*N*).

        Returns:
            List of indices into ``self.population``, best fitness first.
        """
        indexed: List[Tuple[int, float]] = [
            (i, m.fitness_score) for i, m in enumerate(self.population)
        ]
        indexed.sort(key=lambda pair: pair[1], reverse=True)
        return [i for i, _ in indexed]

    # ------------------------------------------------------------------
    # Private: strategy-specific index sampling
    # ------------------------------------------------------------------

    def _roulette_wheel_indices(
        self,
        n: int,
        *,
        exclude: Optional[int] = None,
    ) -> List[int]:
        """GA selection: softmax-weighted sampling without replacement.

        Computes fitness for each eligible member, converts to
        selection probabilities via softmax (parameterised by
        ``self.temperature``), then samples *n* distinct indices without
        replacement.

        A numerically stable softmax is used: ``exp(f - f_max) / Z``.

        Args:
            n: Number of indices to sample.
            exclude: Index to exclude from the candidate pool.

        Returns:
            List of *n* distinct integer indices into ``self.population``.
        """
        # Build candidate pool
        candidates: List[int] = []
        fitness_values: List[float] = []
        for i, member in enumerate(self.population):
            if i == exclude:
                continue
            candidates.append(i)
            fitness_values.append(member.fitness_score)

        if len(candidates) == 0:
            return []

        # Softmax with temperature
        temp: float = max(self.temperature, 1e-8)
        scaled: List[float] = [f / temp for f in fitness_values]
        max_scaled: float = max(scaled)
        exp_values: List[float] = [math.exp(f - max_scaled) for f in scaled]
        total: float = sum(exp_values)
        probabilities: List[float] = [e / total for e in exp_values]

        # Sample without replacement
        selected: List[int] = []
        remaining_candidates: List[int] = list(candidates)
        remaining_probs: List[float] = list(probabilities)

        for _ in range(n):
            # Re-normalize after each draw
            prob_sum: float = sum(remaining_probs)
            if prob_sum <= 1e-12:
                # Degenerate: all fitness ≈ equal → uniform
                norm_probs: List[float] = [
                    1.0 / len(remaining_candidates)
                ] * len(remaining_candidates)
            else:
                norm_probs = [p / prob_sum for p in remaining_probs]

            # Weighted random choice
            r: float = _random.random()
            cumulative: float = 0.0
            chosen_local: int = 0
            for j, p in enumerate(norm_probs):
                cumulative += p
                if r < cumulative:
                    chosen_local = j
                    break

            selected.append(remaining_candidates[chosen_local])
            remaining_candidates.pop(chosen_local)
            remaining_probs.pop(chosen_local)

        return selected

    def _uniform_random_indices(
        self,
        n: int,
        *,
        exclude: Optional[int] = None,
    ) -> List[int]:
        """DE selection: uniform random sampling without replacement.

        Args:
            n: Number of indices to sample.
            exclude: Index to exclude from the candidate pool.

        Returns:
            List of *n* distinct integer indices into ``self.population``.
        """
        candidates: List[int] = [
            i for i in range(len(self.population)) if i != exclude
        ]
        return _random.sample(candidates, n)


# ---------------------------------------------------------------------
# EvoPrompt Gradient Computer
# ---------------------------------------------------------------------


class EvoPromptGradientComputer(GradientComputer):
    """EvoPrompt gradient computer.

    Behaviour depends on the evolutionary strategy:

    **GA**: Deterministic score summary (no LLM calls).  Produces one
    ``TextGradient`` per task containing the average numeric score.
    The optimizer infers improvement direction from the population fitness.

    **DE**: LLM-based difference extraction.  Samples two random prompts
    (P_r1, P_r2) from the population and asks the LLM to identify the
    different parts between them.  The resulting JSON dict is the analog
    of *P_r1 − P_r2* in the standard DE formula.

    Aliases: ``"evo_prompt"``, ``"evoprompt"``.
    """

    aliases = ["evo_prompt", "evoprompt"]

    # ------------------------------------------------------------------
    # GA: score summary (no LLM)
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_ga_summary(
        *,
        feedbacks: Dict[Task, List[Union[NumericFeedback, TextualFeedback]]],
        tasks: List[Task],
    ) -> Dict[Task, List[TextGradient]]:
        """GA gradient: deterministic score summary, no LLM calls."""
        result: Dict[Task, List[TextGradient]] = {}
        for task, feedback_list in feedbacks.items():
            scores = [
                fb.value for fb in feedback_list if isinstance(fb, NumericFeedback)
            ]
            if len(scores) > 0:
                avg = sum(scores) / len(scores)
                result[task] = [TextGradient(
                    task_name=task.task_name,
                    gradient_text=f"Average score: {avg:.4f}",
                    based_on_feedbacks=[],
                    gradient_prompt=None,
                )]
            else:
                result[task] = []
        return result

    # ------------------------------------------------------------------
    # DE: LLM-based difference extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _build_diff_prompt(
        *,
        prompt_a: PromptTemplate,
        prompt_b: PromptTemplate,
    ) -> str:
        """Build the difference-extraction meta-prompt for DE.

        Asks the LLM to compare two prompts and return a JSON dict mapping
        differing parts of Prompt 1 to their counterparts in Prompt 2.
        This is the analog of *P_r1 − P_r2* in standard DE.
        """
        return (
            "We have 2 prompts for the same task that will be given to you, "
            "you need to analyze both the prompts and find differences "
            "between the prompts.\n\n"
            "## Prompt 1:\n"
            f"{prompt_a.render_instructions()}\n\n"
            "## Prompt 2:\n"
            f"{prompt_b.render_instructions()}\n\n"
            "Return the different parts of the prompts from both prompts "
            "in a JSON Format:\n\n"
            "{\n"
            '  "Part-of-Prompt_1": "Corresponding Part of Prompt 2",\n'
            '  "Part-of-Prompt_1": "Corresponding Part of Prompt 2"\n'
            "}\n\n"
            "DO NOT include any explanations or text outside the JSON."
        )

    @validate
    def compute(
        self,
        feedbacks: Dict[Task, List[Union[NumericFeedback, TextualFeedback]]],
        prompt_template: PromptTemplate,
        tasks: List[Task],
        llm_pool: Optional[Any],
        gradient_batch_size: int,
        verbosity: int = 1,
        *,
        use_textual_feedback: bool = False,
        predictions: Optional[List[PredictionResult]] = None,
        ground_truths: Optional[List[DatasetSample]] = None,
        input_col_labels: Optional[Dict[str, str]] = None,
        gradient_task_strategy: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[Task, List[TextGradient]]:
        """Compute gradients — strategy-dependent.

        For **GA**: returns deterministic score summary (no LLM).

        For **DE**: samples two random population members, calls the LLM
        to extract differences, and returns the result as a ``TextGradient``
        whose ``gradient_text`` is the JSON dict of differences.

        kwargs must contain:
        - ``strategy``: ``"ga"`` or ``"de"``
        - ``sampler``: ``EvoPromptSampler`` (for DE sampling)
        """
        strategy: str = kwargs.get("strategy", "ga")

        if strategy == "ga":
            return self._compute_ga_summary(feedbacks=feedbacks, tasks=tasks)

        # --- DE: LLM-based difference extraction ---
        sampler: Optional[EvoPromptSampler] = kwargs.get("sampler")
        if sampler is None or len(sampler.population) < 2:
            # Fall back to GA summary if population too small
            return self._compute_ga_summary(feedbacks=feedbacks, tasks=tasks)

        parents = sampler.sample_parents(2)
        prompt_a, prompt_b = parents[0].prompt_template, parents[1].prompt_template

        diff_prompt: str = self._build_diff_prompt(
            prompt_a=prompt_a, prompt_b=prompt_b,
        )
        prompts_to_send = apply_prompt_suffix([diff_prompt], llm_pool)
        responses = llm_pool.call_llm_batch(
            prompts=prompts_to_send,
            verbosity=verbosity,
        ).result(timeout=promptmoo_config.defaults.batch_invocation_timeout)

        diff_text: str = responses[0] if len(responses) > 0 else "{}"

        result: Dict[Task, List[TextGradient]] = {}
        for task in tasks:
            result[task] = [TextGradient(
                task_name=task.task_name,
                gradient_text=diff_text,
                based_on_feedbacks=[],
                gradient_prompt=diff_prompt,
            )]
        return result


# ---------------------------------------------------------------------
# EvoPrompt Optimizer (stub — full implementation pending)
# ---------------------------------------------------------------------


class EvoPromptOptimizer(PromptOptimizer):
    """EvoPrompt-specific optimizer using LLM-based crossover and mutation.

    **GA operations:**

    - *Crossover*: "Here are two prompts. Combine them into a single new
      prompt that inherits the best qualities of each."
    - *Mutation*: "Alter this prompt slightly, introducing a random variation."

    **DE operations:**

    - *Mutate differences*: Given the JSON differences extracted by the
      gradient computer, ask the LLM to mutate them (analog of scaling
      factor *F*).
    - *Incorporate*: Take the mutated differences and the base prompt,
      ask the LLM to build a new prompt incorporating them (analog of
      *P_base + F·(P_r1 − P_r2)*).

    Aliases: ``"evo_prompt"``, ``"evoprompt"``.
    """

    aliases = ["evo_prompt", "evoprompt"]

    # ------------------------------------------------------------------
    # Meta-prompt builders
    # ------------------------------------------------------------------

    @staticmethod
    def _build_crossover_prompt(
        *,
        parent_a: PromptTemplate,
        parent_b: PromptTemplate,
    ) -> str:
        """GA crossover: combine two parent prompts."""
        return (
            "You are a serial Prompt Optimizer. Your task is to combine "
            "two prompts into a single new prompt that inherits the best "
            "qualities of each.\n\n"
            "## Prompt A:\n"
            f"{parent_a.render_instructions()}\n\n"
            "## Prompt B:\n"
            f"{parent_b.render_instructions()}\n\n"
            "Create a new prompt that combines the strongest elements of "
            "both prompts above. Return ONLY the improved instruction text, "
            "with no extra commentary."
        )

    @staticmethod
    def _build_mutation_prompt(
        *,
        parent: PromptTemplate,
    ) -> str:
        """GA mutation: introduce a random variation."""
        return (
            "You are a serial Prompt Optimizer. Your task is to alter the "
            "following prompt slightly, introducing a creative variation "
            "that may improve its performance.\n\n"
            "## Original Prompt:\n"
            f"{parent.render_instructions()}\n\n"
            "Produce a modified version of the prompt. Return ONLY the "
            "modified instruction text, with no extra commentary."
        )

    @staticmethod
    def _build_mutate_diffs_prompt(
        *,
        differences_json: str,
    ) -> str:
        """DE step 2: mutate the extracted differences.

        The differences JSON was produced by the gradient computer
        (P_r1 − P_r2).  This prompt asks the LLM to introduce creative
        variations (analog of scaling factor F).
        """
        return (
            "You are a serial Prompt Optimizer. Below is a JSON object "
            "describing the differences between two prompts. Your task is "
            "to mutate these differences — introduce creative variations "
            "that may lead to better performance.\n\n"
            "## Differences:\n"
            f"{differences_json}\n\n"
            "Return a mutated version of the differences in the same JSON "
            "format. Return ONLY the JSON, with no extra commentary."
        )

    @staticmethod
    def _build_incorporate_prompt(
        *,
        base_prompt: PromptTemplate,
        mutated_differences: List[str],
    ) -> str:
        """DE step 3: incorporate mutated differences into the base prompt.

        The analog of *P_base + F·(P_r1 − P_r2)*.
        Returns a prompt asking the LLM to build a new instruction.
        """
        diff_lines = "\n".join(
            f"{i + 1}. {d}" for i, d in enumerate(mutated_differences)
        )
        return (
            "You are a serial Prompt Optimizer and your task is to take "
            "the base prompt and the mutated differences, and build a new "
            "prompt that builds on the base prompt by incorporating the "
            "mutated differences.\n\n"
            "## Base-Prompt\n"
            f"{base_prompt.render_instructions()}\n\n"
            "## Mutated Differences\n"
            f"{diff_lines}\n\n"
            "Create a new improved prompt that incorporates the mutated "
            "differences into the base prompt. Return ONLY the improved "
            "instruction text, with no extra commentary."
        )

    @staticmethod
    def _parse_json_diffs(response: str) -> List[str]:
        """Parse the LLM's JSON diff response into a list of strings.

        Handles both the initial diff extraction (keys → values) and the
        mutated diff response.  Falls back to treating the entire response
        as a single diff if JSON parsing fails.
        """
        try:
            from ..types import clean_json_response
            import json

            cleaned = clean_json_response(response)
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                return [f"{k}: {v}" for k, v in parsed.items()]
            if isinstance(parsed, list):
                return [str(item) for item in parsed]
        except Exception:
            pass
        # Fallback: return the raw text as a single diff
        return [response.strip()]

    # ------------------------------------------------------------------
    # Main interface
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
        """Build the meta-prompt for the evolutionary operation.

        The ``kwargs`` must contain:
        - ``operation``: ``"crossover"``, ``"mutation"``, ``"de_mutate_diff"``,
          or ``"de_incorporate"``.
        - ``parent_a`` / ``parent_b``: ``PromptTemplate`` (for crossover).
        - ``parent``: ``PromptTemplate`` (for mutation).
        - ``differences_json``: str (for de_mutate_diff).
        - ``base_prompt``: ``PromptTemplate`` (for de_incorporate).
        - ``mutated_differences``: ``List[str]`` (for de_incorporate).

        Returns:
            Meta-prompt string.
        """
        operation: str = kwargs.get("operation", "crossover")

        if operation == "crossover":
            parent_a: PromptTemplate = kwargs["parent_a"]
            parent_b: PromptTemplate = kwargs["parent_b"]
            return self._build_crossover_prompt(
                parent_a=parent_a, parent_b=parent_b,
            )

        if operation == "mutation":
            parent: PromptTemplate = kwargs["parent"]
            return self._build_mutation_prompt(parent=parent)

        if operation == "de_mutate_diff":
            differences_json: str = kwargs["differences_json"]
            return self._build_mutate_diffs_prompt(
                differences_json=differences_json,
            )

        if operation == "de_incorporate":
            base_prompt: PromptTemplate = kwargs["base_prompt"]
            mutated_differences: List[str] = kwargs["mutated_differences"]
            return self._build_incorporate_prompt(
                base_prompt=base_prompt,
                mutated_differences=mutated_differences,
            )

        raise ValueError(
            f"EvoPromptOptimizer: unknown operation {operation!r}. "
            f"Must be 'crossover', 'mutation', 'de_mutate_diff', "
            f"or 'de_incorporate'."
        )

    @validate
    def parse_meta_prompt_response(
        self,
        *,
        response: str,
        tasks: List[Task],
        **kwargs: Any,
    ) -> Dict[str, str]:
        """Parse the optimizer LLM response into a task → instruction dict.

        Uses ``extract_instructions_json`` for structured responses.
        For DE diff/mutate operations, the raw text is also accepted.
        """
        task_names: List[str] = [t.task_name for t in tasks]
        return extract_instructions_json(response, task_names=task_names)

    # ------------------------------------------------------------------
    # DE pipeline helpers (called by EvoPrompt._run_optimize)
    # ------------------------------------------------------------------

    def mutate_differences(
        self,
        *,
        differences_json: str,
        llm_pool: Any,
        verbosity: int = 1,
    ) -> List[str]:
        """DE step 2: ask the LLM to mutate extracted differences.

        Args:
            differences_json: JSON string of differences from gradient computer.
            llm_pool: LLM pool for calling the optimizer LLM.
            verbosity: Logging level.

        Returns:
            List of mutated difference strings.
        """
        meta = self._build_mutate_diffs_prompt(
            differences_json=differences_json,
        )
        prompts = apply_prompt_suffix([meta], llm_pool)
        responses = llm_pool.call_llm_batch(
            prompts=prompts,
            verbosity=verbosity,
        ).result(timeout=promptmoo_config.defaults.batch_invocation_timeout)
        response = responses[0] if len(responses) > 0 else "{}"
        return self._parse_json_diffs(response)

    def incorporate_into_base(
        self,
        *,
        base_prompt: PromptTemplate,
        mutated_differences: List[str],
        llm_pool: Any,
        tasks: List[Task],
        verbosity: int = 1,
    ) -> Dict[str, str]:
        """DE step 3: incorporate mutated differences into base prompt.

        Returns:
            Dict mapping task_name → new instruction string.
        """
        meta = self._build_incorporate_prompt(
            base_prompt=base_prompt,
            mutated_differences=mutated_differences,
        )
        prompts = apply_prompt_suffix([meta], llm_pool)
        responses = llm_pool.call_llm_batch(
            prompts=prompts,
            verbosity=verbosity,
        ).result(timeout=promptmoo_config.defaults.batch_invocation_timeout)
        response = responses[0] if len(responses) > 0 else ""
        return self.parse_meta_prompt_response(
            response=response, tasks=tasks,
        )


# ---------------------------------------------------------------------
# EvoPrompt Algorithm
# ---------------------------------------------------------------------
class EvoPrompt(PromptAlgorithm):
    """EvoPrompt algorithm implementation (Guo et al., ICLR 2024).

    Maintains a population of prompt candidates and evolves them using
    LLM-based crossover and mutation operators within either a Genetic
    Algorithm (GA) or Differential Evolution (DE) framework.

    The user provides an initial ``List[PromptTemplate]`` which seeds the
    population.  The sampler keeps at most *K = len(initial_prompts)*
    members — the top-K most fit prompts at any time.

    Core loop (per optimization step):
    1. Predict — generate predictions using the current best prompt.
    2. Compute Losses — evaluate fitness of each population member.
    3. Compute Gradients — deterministic score summary (no LLM).
    4. Optimize — select parents, evolve offspring, update population.

    Key hyperparameters:
        strategy: ``"ga"`` (Genetic Algorithm) or ``"de"`` (Differential Evolution).
        initial_prompts: Seed prompts provided by the user.  The population
            size K equals ``len(initial_prompts)``.

    DE uses strict 1-to-1 replacement: offspring replaces parent only if its
    ``fitness_score`` is strictly higher.

    Aliases: ``"evo_prompt"``, ``"evoprompt"``.
    """

    aliases = ["evo_prompt", "evoprompt"]

    # Evolutionary strategy
    strategy: Literal["ga", "de"] = "ga"

    # Seed prompts — population size K = len(initial_prompts).
    initial_prompts: List[Any] = Field(default_factory=list)  # List[PromptTemplate]

    # Components
    loss_computer: Dict[str, Any] = Field(
        default_factory=lambda: {"name": "task-level"}
    )
    gradient_computer: Dict[str, Any] = Field(
        default_factory=lambda: {"name": "evo_prompt"}
    )
    prompt_optimizer: Dict[str, Any] = Field(
        default_factory=lambda: {"name": "evo_prompt"}
    )

    # Task losses: task_name -> metric name
    task_losses: Dict[str, str] = Field(default_factory=dict)

    # Paper-faithful defaults: no LLM-generated textual feedback or gradients.
    loss_llm: Optional[Any] = None
    gradient_llm: Optional[Any] = None

    # LLM temperatures
    task_llm_temperature: Optional[float] = Field(default=0.0, ge=0.0, le=2.0)
    optimizer_llm_temperature: Optional[float] = Field(default=1.0, ge=0.0, le=2.0)

    # Population and sampler (mutable per-run state)
    _population: List[EvoPromptPopulationMember] = PrivateAttr(
        default_factory=list
    )
    _sampler: Optional[EvoPromptSampler] = PrivateAttr(default=None)

    @property
    def population(self) -> List[EvoPromptPopulationMember]:
        """Current population of evaluated prompt candidates."""
        return self._population

    @property
    def sampler(self) -> EvoPromptSampler:
        """Lazy-initialized sampler with capacity = len(initial_prompts).

        Re-created when the population reference changes (e.g. after pruning).
        """
        if self._sampler is None or self._sampler.population is not self._population:
            self._sampler = EvoPromptSampler(
                strategy=self.strategy,
                capacity=len(self.initial_prompts),
                population=self._population,
            )
        return self._sampler

    @classmethod
    def pre_initialize(cls, data: dict) -> None:
        """Default batch sizes and force unused LLMs to None.

        EvoPrompt evaluates the entire training batch as one unit (one
        aggregate score per task per population member).  Loss LLM is
        never used (scoring is programmatic).  Gradient LLM is only
        used for DE's difference-extraction step; GA forces it to None.
        """
        batch_size = data.get("batch_size")
        if batch_size is not None:
            if data.get("loss_batch_size") is None:
                data["loss_batch_size"] = batch_size
            if data.get("gradient_batch_size") is None:
                data["gradient_batch_size"] = batch_size

        if data.get("loss_llm") is not None:
            warnings.warn(
                "EvoPrompt does not use a loss LLM (scoring is programmatic). "
                "The provided loss_llm will be ignored and set to None.",
                stacklevel=2,
            )
        data["loss_llm"] = None

        # GA does not need a gradient LLM (score summary only).
        # DE needs it for difference extraction.
        strategy = data.get("strategy", "ga")
        if strategy == "ga" and data.get("gradient_llm") is not None:
            warnings.warn(
                "EvoPrompt GA does not use a gradient LLM. "
                "The provided gradient_llm will be ignored and set to None.",
                stacklevel=2,
            )
            data["gradient_llm"] = None

    def post_initialize(self) -> None:
        """Validate batch sizes match training batch."""
        if self.loss_batch_size != self.batch_size:
            raise ValueError(
                f"EvoPrompt requires loss_batch_size == batch_size "
                f"(got loss_batch_size={self.loss_batch_size}, "
                f"batch_size={self.batch_size})."
            )
        if self.gradient_batch_size != self.batch_size:
            raise ValueError(
                f"EvoPrompt requires gradient_batch_size == batch_size "
                f"(got gradient_batch_size={self.gradient_batch_size}, "
                f"batch_size={self.batch_size})."
            )

    # ------------------------------------------------------------------
    # Abstract method implementations
    # ------------------------------------------------------------------

    def _get_algorithm_context(
        self, step: int, batch: Optional[Batch] = None
    ) -> Dict[str, Any]:
        """Build EvoPrompt-specific context for pipeline components.

        Returns:
            Dict with keys: population, sampler, strategy, loss_functions.
        """
        loss_functions: Dict[str, Dict[str, Any]] = {}
        for task in self.tasks:
            if task.task_name in self.task_losses:
                loss_functions[task.task_name] = self._build_loss_fn_config(
                    task_name=task.task_name,
                    use_textual=False,
                )
            else:
                raise ValueError(
                    f"Unsupported task: {task.task_name}. "
                    f"Add it to task_losses."
                )

        return {
            "population": self._population,
            "sampler": self.sampler,
            "strategy": self.strategy,
            "loss_functions": loss_functions,
            "task_demonstrations": self._require_task_demonstrations(),
        }

    def _before_optimize(
        self,
        *,
        step: int,
        feedbacks: Dict,
        gradients: Dict,
        current_prompt: PromptTemplate,
    ) -> None:
        """Evaluate the current prompt and add it to the population.

        Called after Steps 2-3 (loss + gradient) but before Step 4
        (optimize).  Creates an ``EvoPromptPopulationMember`` from the
        current prompt's per-task ``Metric`` instances and admits it via
        the sampler's ``add_or_replace`` (top-K cap).
        """
        # Build per-objective Metric list (one per task)
        performance: List[Metric] = []
        for task in self.tasks:
            task_fbs = [
                fb for fb in feedbacks.get(task, [])
                if isinstance(fb, NumericFeedback)
            ]
            if len(task_fbs) > 0:
                performance.append(task_fbs[0].metric)
            else:
                # Fallback: zero-valued metric matching the configured metric
                metric_name = self.task_losses.get(task.task_name, "accuracy")
                metric_cls = Metric.get_subclass(metric_name)
                performance.append(metric_cls(value=0.0))

        member = EvoPromptPopulationMember(
            member_id=len(self._population),
            prompt_template=current_prompt,
            performance_list=performance,
            metadata={"step": step},
        )
        self.sampler.add_or_replace(member)
        # Keep _population in sync (sampler.population IS self._population)
        self._sampler = None  # force re-creation on next access

    def _update_state(
        self,
        step: int,
        feedbacks: Dict,
        gradients: Dict,
        current_prompt: PromptTemplate,
        new_prompt: PromptTemplate,
        all_candidates: Optional[List[PromptTemplate]] = None,
        all_candidate_scores: Optional[List[Dict[Task, List[NumericFeedback]]]] = None,
    ) -> None:
        """Update population after an optimization step.

        Each evaluated candidate is wrapped as an ``EvoPromptPopulationMember``
        with ``Metric`` instances in ``performance_list`` and admitted via the
        sampler's ``add_or_replace`` (top-K cap enforced for both GA and DE).
        """
        if all_candidates is not None and all_candidate_scores is not None:
            for cand, cand_scores in zip(all_candidates, all_candidate_scores):
                # Build per-objective Metric list for this candidate
                performance: List[Metric] = []
                for task in self.tasks:
                    task_fbs = cand_scores.get(task, [])
                    metrics = [
                        fb.metric for fb in task_fbs
                        if isinstance(fb, NumericFeedback)
                    ]
                    if len(metrics) > 0:
                        performance.append(metrics[0])
                    else:
                        metric_name = self.task_losses.get(task.task_name, "accuracy")
                        metric_cls = Metric.get_subclass(metric_name)
                        performance.append(metric_cls(value=0.0))

                member = EvoPromptPopulationMember(
                    member_id=len(self._population),
                    prompt_template=cand,
                    performance_list=performance,
                    metadata={"step": step, "source": "candidate"},
                )
                self.sampler.add_or_replace(member)

        # Invalidate sampler cache to pick up any changes
        self._sampler = None

        if self.verbosity >= 2:
            cap = len(self.initial_prompts)
            print(
                f"\n[EvoPrompt Debug] Population ({len(self._population)}/{cap}):"
            )
            for i, m in enumerate(self._population):
                print(f"  [{i}] {m}")

    def _serialize_algorithm_context(self, *, step: int) -> Dict[str, Any]:
        """Serialize algorithm context for observability logging."""
        return {
            "population_size": len(self._population),
            "population_capacity": len(self.initial_prompts),
            "strategy": self.strategy,
            "loss_functions": {
                task.task_name: self._build_loss_fn_config(
                    task_name=task.task_name,
                    use_textual=False,
                )
                for task in self.tasks
                if task.task_name in self.task_losses
            },
            "population_fitness": [
                m.fitness_score for m in self._population
            ],
        }

    def _serialize_algorithm_state(self) -> Dict[str, Any]:
        """Serialize algorithm state for observability logging."""
        return {
            "strategy": self.strategy,
            "population_size": len(self._population),
            "population_capacity": len(self.initial_prompts),
            "population": [
                {
                    "member_id": m.member_id,
                    "instructions": m.instructions,
                    "fitness_score": m.fitness_score,
                    "performance_list": [
                        {"name": met.name, "value": met.value, "direction": met.optimization_direction}
                        for met in m.performance_list
                    ],
                }
                for m in self._population
            ],
        }

