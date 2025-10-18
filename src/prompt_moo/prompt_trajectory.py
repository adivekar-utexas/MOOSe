import heapq
from typing import Any, Dict, List, Union

from morphic import Typed
from pydantic import conint


class TrajectoryElement(Typed):
    """Represents a single point in the optimization trajectory.

    For OPRO, this tracks:
    - The prompt instructions used
    - The scores achieved
    - The gradients computed
    - Loss function metadata
    """

    loss_fns: Dict[str, Any]  # Map of task_name -> loss function config
    scores: Dict[str, Dict[str, float]]  # Map of task_name -> {metric: score}
    grads: Dict[str, str]  # Map of task_name -> gradient text
    instructions: Union[str, Dict[str, str]]  # Prompt instructions

    def ranking_metric(self) -> float:
        """Compute the combined ranking metric across all tasks.

        For simplicity, we sum all scores. In OPRO, higher scores are better
        (we use negative loss values, so higher = better).

        Returns:
            Combined metric for ranking (higher is better)
        """
        if len(self.scores) == 0:
            return 0.0

        metric = 0.0
        for task_name, task_scores in self.scores.items():
            # Sum all metrics for this task
            # In the new architecture, numeric feedback is typically negative loss
            # so higher values are better
            metric += sum(task_scores.values())

        return metric

    def __lt__(self, other):
        return self.ranking_metric() < other.ranking_metric()

    def __le__(self, other):
        return self.ranking_metric() <= other.ranking_metric()

    def __gt__(self, other):
        return self.ranking_metric() > other.ranking_metric()

    def __ge__(self, other):
        return self.ranking_metric() >= other.ranking_metric()

    def __eq__(self, other):
        return self.ranking_metric() == other.ranking_metric()

    def __ne__(self, other):
        return self.ranking_metric() != other.ranking_metric()


class PromptTrajectory(Typed):
    k: conint(ge=1)
    _heap: List = []

    def _compute_metric(self, element: TrajectoryElement) -> float:
        """
        Compute the value to push in the heap.
        Use negative to simulate max-heap (higher rank_metric = better).
        """
        return -element.ranking_metric()

    def push(self, element: TrajectoryElement):
        """Push a new element into the heap and maintain top-k."""
        metric = self._compute_metric(element)
        heapq.heappush(self._heap, (metric, element))
        if len(self._heap) > self.k:
            heapq.heappop(self._heap)

    def get_topk(self) -> List[TrajectoryElement]:
        """Return elements sorted by descending ranking metric."""
        return [e for _, e in sorted(self._heap, key=lambda x: x[0])]

    def __len__(self):
        return len(self._heap)

    def get_top_k_str(self) -> str:
        """Return a string representation of the top-k elements."""
        return "\n".join([str(e) for e in self.get_topk()])
