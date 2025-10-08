from morphic import Registry
from typing import Dict
from lib.utils.llm_utils import PromptPrediction
from lib.utils.tasks_utils import Task
from lib.utils.loss_fn_utils import LossFunction
from lib.utils.prompt_template_utils import PromptTemplate

## Use typed class
class TextualFeedback(Registry): ## Example Level
  aliases = ["feedback", "text-f"]

  def __init__(self, prompt_template: PromptTemplate, loss_fns: Dict[Task, LossFunction], prediction: PromptPrediction):
    self.prompt_template : PromptTemplate = prompt_template
    self.prediction : PromptPrediction = prediction
    self.loss_fns : Dict[Task, LossFunction] = loss_fns
    self.scores : Dict[str, float] = self.get_scores()
    self.reflections : Dict[str, str] = self.get_reflections()

  def get_scores(self) -> Dict[str, float]:
    scores = {}
    for task, loss_fn in self.loss_fns.items():
      scores[task.task_name] = loss_fn.evals

    return scores

  def get_reflections(self) -> Dict[str, str]:
    reflections = {}
    for task, loss_fn in self.loss_fns.items():
      reflections[task.task_name] = loss_fn.reflection

    return reflections