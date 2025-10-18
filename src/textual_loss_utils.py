from morphic import Typed
from typing import Dict, List, Any
from src.tasks_utils import Task
from src.loss_fn_utils import LossFunction
from src.prompt_template_utils import PromptTemplate

class TextualFeedback(Typed):
  task_prompt_template : PromptTemplate
  loss_fns : Dict[Task, LossFunction]
  prediction : Dict[str, Any]

  def get_scores(self, prediction_results : List[Dict[str, Dict[str, Any]]]) -> Dict[str, float]:
    scores = {}
    for task, loss_fn in self.loss_fns.items():
      scores[task.task_name] = loss_fn.compute_eval_metric(prediction_results)
    return scores

  def get_reflections(self) -> Dict[str, str]:
    reflections = {}
    for task, loss_fn in self.loss_fns.items():
      reflections[task.task_name] = loss_fn.compute_reflection(prediction_result=self.prediction)

    return reflections