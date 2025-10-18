from morphic import Typed
from typing import Dict, List, Any
from src.tasks_utils import Task
from src.loss_fn_utils import LossFunction
from src.prompt_template_utils import PromptTemplate

class TextualFeedback(Typed):
  task_prompt_template : PromptTemplate
  loss_fns : Dict[Task, LossFunction]
  prediction : Dict[str, Any]

  def get_scores(self, prediction_results : List[Dict[str, Dict[str, Any]]]) -> Dict[str, Dict[str, float]]:
    """
    Output Format:
    {task_name : {loss_fn_name : score}, ..}
    """
    scores : Dict[str, Dict[str, float]] = {}
    for task, loss_fn in self.loss_fns.items():
      loss_name = loss_fn.aliases[0] if hasattr(loss_fn, "aliases") and loss_fn.aliases else loss_fn.__class__.__name__
      score_val = loss_fn.compute_eval_metric(prediction_results)
      scores[task.task_name] = {loss_name: score_val}
    return scores

  def get_reflections(self) -> Dict[str, str]:
    reflections = {}
    for task, loss_fn in self.loss_fns.items():
      reflections[task.task_name] = loss_fn.compute_reflection(prediction_result=self.prediction)

    return reflections