import heapq
from typing import Dict, Union, List
from morphic import Registry
from lib.utils.llm_utils import PromptPrediction
from lib.utils.tasks_utils import Task
from lib.utils.loss_fn_utils import LossFunction

class TopKHeapElement(Registry):
  def __init__(
    self,
    loss_fns: Dict[Task, LossFunction],
    scores: Dict[str, float],
    grads: Dict[str, str],
    instructions: Union[str, Dict[str, str]],
  ):
    self.loss_fns: Dict[Task, LossFunction] = loss_fns
    self.scores: Dict[str, float] = scores
    self.instructions: Union[str, Dict[str, str]] = instructions
    self.grads: Dict[str, str] = grads

  def average_score(self) -> float:
    """Compute the average of all scores."""
    if not self.scores:
        return 0.0
    return sum(self.scores.values()) / len(self.scores)


class TopKHeap(Registry):
  def __init__(self, k: int = 10):
    self.k: int = k
    self._heap: List = []  # will store tuples (metric, TopKHeapElement)
    self._mode: str | None = None  # 'max' or 'min' determined by first element pushed

  def _determine_mode(self, element: TopKHeapElement) -> str:
    """Check all loss function types and determine ranking mode."""
    types = {lf.type for lf in element.loss_fns.values()}
    if len(types) == 1:
      t = types.pop()
      if t not in {"max", "min"}:
        raise ValueError(f"Unknown loss type: {t}")
      return t
    else:
      raise ValueError("Mixed loss types in loss_fns — cannot rank consistently")

  def _compute_metric(self, element: TopKHeapElement) -> float:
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

  def push(self, element: TopKHeapElement):
    """Push a new element into the heap and maintain top-k."""
    if self._mode is None:
      self._mode = self._determine_mode(element)

    metric = self._compute_metric(element)
    heapq.heappush(self._heap, (metric, element))
    if len(self._heap) > self.k:
      heapq.heappop(self._heap)

  def get_topk(self) -> List[TopKHeapElement]:
    """Return elements sorted according to ranking mode."""
    if self._mode == "max":
      # Convert back to max order by sorting by -metric
      return [e for _, e in sorted(self._heap, key=lambda x: x[0])]
    else:
      # Already min-sorted
      return [e for _, e in sorted(self._heap, key=lambda x: x[0])]

  def __len__(self):
    return len(self._heap)
