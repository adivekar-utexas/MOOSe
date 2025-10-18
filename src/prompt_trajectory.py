import heapq
from pydantic import conint
from typing import Dict, Union, List
from morphic import Typed, MutableTyped
from src.tasks_utils import Task
from src.loss_fn_utils import LossFunction

class TrajectoryElement(Typed):
  loss_fns: Dict[Task, LossFunction]
  scores: Dict[str, Dict[str, float]]
  grads: Dict[str, str]
  instructions: Union[str, Dict[str, str]]

  def ranking_metric(self) -> float:
    """
    Compute the combined ranking metric using individual loss function types.
    - For 'max' losses: add the score
    - For 'min' losses: subtract the score
    """
    if not self.loss_fns or not self.scores:
      return 0.0

    metric = 0.0
    for task, lf in self.loss_fns.items():
      task_name = task.task_name
      if task_name not in self.scores:
        continue  # skip if score not computed

      score = self.scores[task_name][lf.aliases[0]]
      if lf.type == "max":
        metric += score
      elif lf.type == "min":
        metric -= score
      else:
        raise ValueError(f"Unknown loss type: {lf.type}")

    return metric


class PromptTrajectory(MutableTyped):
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
