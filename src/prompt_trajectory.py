import heapq
from pydantic import conint
from typing import Dict, Union, List
from morphic import Typed, MutableTyped
from src.tasks_utils import Task
from src.loss_fn_utils import LossFunction

class TrajectoryElement(Typed):
  loss_fns : Dict[Task, LossFunction]
  scores : Dict[str, float]
  grads : Dict[str, str]
  instructions: Union[str, Dict[str, str]]

  def average_score(self) -> float:
    """Compute the average of all scores."""
    if not self.scores:
        return 0.0
    return sum(self.scores.values()) / len(self.scores)


class PromptTrajectory(MutableTyped):
  k : conint(ge=1)
  _heap : List = []         # will store tuples (metric, TopKHeapElement)
  _mode : str | None = None # 'max' or 'min' determined by first element pushed

  def _determine_mode(self, element: TrajectoryElement) -> str:
    """Check all loss function types and determine ranking mode."""
    types = {lf.type for lf in element.loss_fns.values()}
    if len(types) == 1:
      t = types.pop()
      if t not in {"max", "min"}:
        raise ValueError(f"Unknown loss type: {t}")
      return t
    else:
      raise ValueError("Mixed loss types in loss_fns — cannot rank consistently")

  def _compute_metric(self, element: TrajectoryElement) -> float:
    """Return the value to use in heap based on mode."""
    avg_score = element.average_score()
    if self._mode == "max":
      # max-heap using negative values because heapq is min-heap by default
      return -avg_score
    elif self._mode == "min":
      # min-heap naturally works by avg_score
      return avg_score
    else:
      raise RuntimeError("Heap mode not set. Push at least one element first.")

  def push(self, element: TrajectoryElement):
    """Push a new element into the heap and maintain top-k."""
    if self._mode is None:
      self._mode = self._determine_mode(element)

    metric = self._compute_metric(element)
    heapq.heappush(self._heap, (metric, element))
    if len(self._heap) > self.k:
      heapq.heappop(self._heap)

  def get_topk(self) -> List[TrajectoryElement]:
    """Return elements sorted according to ranking mode."""
    if self._mode == "max":
      # Convert back to max order by sorting by -metric
      return [e for _, e in sorted(self._heap, key=lambda x: x[0])]
    else:
      # Already min-sorted
      return [e for _, e in sorted(self._heap, key=lambda x: x[0])]

  def __len__(self):
    return len(self._heap)
