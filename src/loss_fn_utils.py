import json
from typing import List, Dict, Literal
from dotenv import load_dotenv
from morphic import MutableTyped
from src.llm_utils import LLM, PromptPrediction
from src.tasks_utils import Task
from src.prompt_template_utils import PromptTemplate
import numpy as np

load_dotenv()
"""
Loss Function: A class that handles the reflection of the predictions, gotten from the sample. It is at Task Level.
"""

class LossFunction(MutableTyped):
  llm : LLM
  type : Literal['min', 'max']
  predictions : List[PromptPrediction]
  reflection_prompt_template : PromptTemplate
  task : Task
  reflection : Dict[str, str] | None = None

  def compute_reflection(self) -> Dict[str, str]:
    if self.reflection is not None:
      return self.reflection
    self.reflection = {self.task.task_name: self.__compute_reflection()}
    return self.reflection

  def compute_eval_metric(self) -> float:
    """
    Compute Accuracy (max) or Cross-Entropy Loss (min) for a single Task.
    The task corresponds to one target variable (e.g., 'fluency').
    """
    var_name = self.task.task_name
    scores_list: List[float] = []

    for preds in self.predictions:
      pred_dict = preds.to_dict()
      target_vars = pred_dict['input']['target_variables']
      scores = pred_dict['output']['scores']

      if var_name not in target_vars or var_name not in scores:
        raise KeyError(
          f"Variable {var_name} not found in prediction. "
          f"Targets: {list(target_vars.keys())}, Scores: {list(scores.keys())}"
        )

      true_label = target_vars[var_name]
      predicted_label = scores[var_name]

      if self.type == 'max':
        acc = 1.0 if predicted_label == true_label else 0.0
        scores_list.append(acc)
      else:
        prob = predicted_label / 5.0
        loss = -np.log(prob + 1e-12)
        scores_list.append(loss)

    return float(np.mean(scores_list) if len(scores_list) > 0 else 0.0)

  def __compute_reflection(self) -> str:
    '''
    Reflect on this single task's evaluation metric using the LLM.
    '''
    eval_text = (
      f"Task: {self.task.task_name} \n"
      # f"Task Description: {self.task.task_description} \n"
      f"Task Type: {self.type} \n"
      f"Task Evaluation: {self.compute_eval_metric()} \n"
    )
    prompt = self.reflection_prompt_template.to_str() + "\n##EVAL METRICS TEXT\n" + eval_text

    # print(f"Calling LLM from pred._compute_reflection(), metric: {self.task.task_name}")
    response = self.llm.call_llm(prompt)
    return response
