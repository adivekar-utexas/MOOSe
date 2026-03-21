"""
Prompt Trajectory: Tracks optimization history for algorithms like OPRO and GPO.

Each trajectory element stores the prompt instructions, the ``NumericFeedback``
objects that scored them (carrying their own ``optimization_direction``), and
optional LLM-generated textual gradients.  The ``PromptTrajectory`` container
maintains a top-k heap ranked by a direction-aware, optionally task-weighted
metric derived from the stored feedbacks.
"""

import heapq
import json
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

from morphic import Typed
from pydantic import PrivateAttr, conint

from .data_structures import NumericFeedback


class TrajectoryElement(Typed):
    """A single point in the optimization trajectory.

    Attributes:
        instructions: The prompt instructions used at this trajectory step.
            Either a single string or a dict mapping task_name -> instruction.
        numeric_scores: Per-task numeric feedback objects.  Each
            ``NumericFeedback`` carries its own ``optimization_direction``,
            so the trajectory never needs to guess which way is "better".
        text_gradients: LLM-generated textual improvement suggestions.
            Empty for algorithms that don't produce them (OPRO, paper-
            faithful GPO).  Populated in GPO hybrid mode.
    """

    instructions: Union[str, Dict[str, str]]
    numeric_scores: Dict[str, List[NumericFeedback]]
    text_gradients: List[str]

    def ranking_key(
        self,
        *,
        metric_priority: List[str],
        task_weights: Optional[Dict[str, float]] = None,
    ) -> Tuple[float, ...]:
        """Compute a lexicographic ranking key for this element.

        For each metric name in ``metric_priority`` (in order), computes
        the weighted average of direction-normalized scores across tasks.
        The result is a tuple suitable for Python's built-in tuple
        comparison (first element is most significant).

        Args:
            metric_priority: Ordered list of metric names.  The first
                metric is the primary sort key, the second is the
                tiebreaker, etc.
            task_weights: Optional mapping of task_name -> weight.
                Weights must sum to 1.  When ``None``, all tasks
                receive equal weight.

        Returns:
            Tuple of floats (one per metric in priority order), where
            higher is always better regardless of the original metric
            direction.
        """
        if len(self.numeric_scores) == 0:
            return tuple(0.0 for _ in metric_priority)

        task_names = list(self.numeric_scores.keys())
        if task_weights is None:
            n = len(task_names)
            weights = {tn: 1.0 / n for tn in task_names}
        else:
            weights = task_weights

        key_parts: List[float] = []
        for metric_name in metric_priority:
            weighted_sum = 0.0
            for task_name, feedbacks in self.numeric_scores.items():
                w = weights.get(task_name, 0.0)
                matching = [fb for fb in feedbacks if fb.metric_name == metric_name]
                if len(matching) > 0:
                    avg = sum(fb.normalized_score for fb in matching) / len(matching)
                    weighted_sum += w * avg
            key_parts.append(weighted_sum)

        return tuple(key_parts)

    def __lt__(self, other: "TrajectoryElement") -> bool:
        raise NotImplementedError(
            "TrajectoryElement comparison requires metric_priority context. "
            "Use PromptTrajectory to manage ordering."
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TrajectoryElement):
            return NotImplemented
        return id(self) == id(other)

    def __hash__(self) -> int:
        return id(self)


class PromptTrajectory(Typed):
    """Maintains a top-k heap of trajectory elements for optimization history.

    The heap retains the k elements with the *highest* ranking keys
    (direction-aware, optionally weighted).  ``get_topk()`` returns them
    sorted according to ``order``.

    Args:
        k: Maximum number of elements to retain.
        order: Sort order for ``get_topk()`` — must be passed explicitly.
            ``"worst_to_best"``: ascending (OPRO recency-bias pattern).
            ``"best_to_worst"``: descending (GPO).
        metric_priority: Ordered list of metric names for lexicographic
            ranking.  The first metric is the primary sort key.  Accepts
            a single string (converted to a one-element list internally).
        task_weights: Optional mapping of task_name -> weight (must sum
            to 1.0).  ``None`` means equal weight across all tasks.
    """

    k: conint(ge=1)
    order: Literal["worst_to_best", "best_to_worst"]
    metric_priority: Union[str, List[str]]
    task_weights: Optional[Dict[str, float]] = None

    _heap: List[Tuple[Tuple[float, ...], int, TrajectoryElement]] = PrivateAttr(
        default_factory=list
    )
    _push_counter: int = PrivateAttr(default=0)

    def model_post_init(self, __context: Any) -> None:
        if isinstance(self.metric_priority, str):
            object.__setattr__(self, "metric_priority", [self.metric_priority])
        if self.task_weights is not None:
            total = sum(self.task_weights.values())
            if abs(total - 1.0) > 1e-6:
                raise ValueError(
                    f"task_weights must sum to 1.0, got {total:.6f}: {self.task_weights}"
                )

    def _ranking_key(self, element: TrajectoryElement) -> Tuple[float, ...]:
        """Compute the ranking key used for heap ordering."""
        return element.ranking_key(
            metric_priority=self.metric_priority,
            task_weights=self.task_weights,
        )

    def push(self, element: TrajectoryElement) -> None:
        """Push a new element and maintain top-k by ranking key.

        Validates that all metrics referenced by ``metric_priority``
        appear in the element's ``numeric_scores``.
        """
        found_metrics = {
            fb.metric_name
            for fbs in element.numeric_scores.values()
            for fb in fbs
        }
        missing = set(self.metric_priority) - found_metrics
        if len(missing) > 0 and len(found_metrics) > 0:
            raise ValueError(
                f"metric_priority references metrics {sorted(missing)} "
                f"not found in element. Available metrics: {sorted(found_metrics)}. "
                f"Set metric_priority to match the metrics your loss computer produces."
            )

        key = self._ranking_key(element)
        self._push_counter += 1
        heapq.heappush(self._heap, (key, self._push_counter, element))
        if len(self._heap) > self.k:
            heapq.heappop(self._heap)

    def get_topk(self) -> List[TrajectoryElement]:
        """Return elements sorted according to ``self.order``.

        ``"worst_to_best"``: ascending ranking key (worst first, best last).
        ``"best_to_worst"``: descending ranking key (best first, worst last).
        """
        ascending = self.order == "worst_to_best"
        sorted_items = sorted(self._heap, key=lambda x: x[0], reverse=not ascending)
        return [elem for _key, _cnt, elem in sorted_items]

    def __len__(self) -> int:
        return len(self._heap)

    def get_top_k_str(self) -> str:
        """Newline-joined ``str()`` of elements in ``get_topk()`` order."""
        return "\n".join([str(e) for e in self.get_topk()])


# ---------------------------------------------------------------------------
# Algorithm-specific subclasses (display logic only)
# ---------------------------------------------------------------------------


class OPROTrajectoryElement(TrajectoryElement):
    """OPRO trajectory element — scores shown as integer percentages."""

    def __str__(self) -> str:
        lines = []
        lines.append(
            "Instructions: "
            + (
                self.instructions
                if isinstance(self.instructions, str)
                else json.dumps(self.instructions)
            )
        )
        lines.append("Scores:")
        for task_name, feedbacks in self.numeric_scores.items():
            for fb in feedbacks:
                lines.append(f"  {task_name} ({fb.metric_name}): {fb.to_score_str()}")
        return "\n".join(lines)


class GPOTrajectoryElement(TrajectoryElement):
    """GPO trajectory element — scores as 4-decimal floats, optional gradients."""

    def __str__(self) -> str:
        lines = []
        lines.append(
            "Instructions: "
            + (
                self.instructions
                if isinstance(self.instructions, str)
                else json.dumps(self.instructions)
            )
        )
        lines.append("Scores:")
        for task_name, feedbacks in self.numeric_scores.items():
            for fb in feedbacks:
                lines.append(f"  {task_name} - {fb.metric_name}: {fb.value:.4f}")
        if len(self.text_gradients) > 0:
            lines.append(f"Textual Gradients ({len(self.text_gradients)}):")
            for idx, grad in enumerate(self.text_gradients, 1):
                lines.append(f"  {idx}. {grad}")
        return "\n".join(lines)
