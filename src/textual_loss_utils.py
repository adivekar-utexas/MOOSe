from morphic import Typed
from typing import Dict
from src.llm_utils import PromptPrediction
from src.tasks_utils import Task
from src.loss_fn_utils import LossFunction
from src.prompt_template_utils import PromptTemplate

## Use typed class
class TextualFeedback(Typed): ## Example Level
  prompt_template : PromptTemplate
  loss_fns : Dict[Task, LossFunction]
  prediction : PromptPrediction

  def get_scores(self) -> Dict[str, float]:
    scores = {}
    for task, loss_fn in self.loss_fns.items():
      scores[task.task_name] = loss_fn.compute_eval_metric()

    return scores

  def get_reflections(self) -> Dict[str, str]:
    reflections = {}
    for task, loss_fn in self.loss_fns.items():
      reflections[task.task_name] = loss_fn.compute_reflection()

    return reflections