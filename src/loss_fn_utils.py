from abc import ABC, abstractmethod
from typing import List, Dict, Literal, Optional, Union, Any
from dotenv import load_dotenv
from morphic import Typed, Registry
from src.llm_utils import LLM
from src.tasks_utils import Task
from src.prompt_template_utils import PromptTemplate
from sklearn.metrics import f1_score
import numpy as np

load_dotenv("._env")
"""
Loss Function: A class that handles the reflection of the predictions, gotten from the sample. It is at Task Level.
"""

class LossFunction(Typed, Registry, ABC):
  llm : LLM
  type : Literal['min', 'max']
  task : Task
  reflection_prompt_template : Optional[PromptTemplate]


  def compute_reflection(self, prediction_result : Dict[str, Any]) -> Dict[str, str]:
    """
    prediction_result is an element from the results list:
    {
      "input" : {...},  # Sample input
      "output" : {"scores" : {...} }, # LLM predicted score
    }
    """

    eval_text = (
      f"Task: {self.task.task_name}\n"
      f"Task Description: {self.task.task_description}\n"
      f"Task Instruction: {self.task.task_instruction}\n"
      f"Objective: {self.type}\n"
    )

    pred_text = '\n'.join(f"{k} : {v}" for k, v in prediction_result["input"]["pred_cols"].items())

    gt_filtered = {
      k : v for k, v in prediction_result["input"]["gt_cols"].items() if k == self.task.task_name
    }

    gt_text = "\n".join(f"{k} : {v}" for k, v in gt_filtered.items())

    output_text = "\n".join(f"{k} : {v}" for k, v, in prediction_result["output"]["scores"].items() if k == self.task.task_name)
    sample_input = (
      f"""Input: \n{pred_text}\n"""
      f"""gt_cols:\n{gt_text}\n"""
      f"""Output: {output_text}\n"""
    )

    if self.reflection_prompt_template is not None:
      prompt = (
        self.reflection_prompt_template.to_str()
        + "\n##EVAL METRIC TEXT\n"
        + eval_text
        + "\nINPUT\n"
        + sample_input
      )
      response = self.llm.call_llm(prompt)
    else:
      raise Exception("No reflection prompt provided")

    reflection = {self.task.task_name: response}
    return reflection

  @abstractmethod
  def compute_eval_metric(self, prediction_results: List[Dict[str, Dict[str, Any]]]) -> float:
    pass

class AccuracyLoss(LossFunction):
  aliases = ["accuracy", "Accuracy", "acc"]

  @classmethod
  def _registry_keys(cls) -> Optional[Union[List[Any], Any]]:
    return ["accuracy", "Accuracy", "acc"]

  def compute_eval_metric(self, prediction_results: List[Dict[str, Dict[str, Any]]]) -> float:
    var_name = self.task.task_name
    acc_scores = []

    for pred_dict in prediction_results:
      targets = pred_dict["input"]["gt_cols"]
      outputs = pred_dict["output"]["scores"]

      if var_name not in targets or var_name not in outputs:
        raise ValueError(f"Variable {var_name} not found in targets or outputs. Targets: {list(targets.keys())}. Outputs: {list(outputs.keys())}")

      true_label = targets[var_name]
      pred_label = outputs[var_name]
      acc_scores.append(1 if true_label == pred_label else 0)

    return np.mean(acc_scores) if acc_scores else 0.0

class LCELoss(LossFunction):
  aliases = ["lce", "LCE", "CE"]

  @classmethod
  def _registry_keys(cls) -> Optional[Union[List[Any], Any]]:
    return ["lce", "LCE", "CE"]

  def compute_eval_metric(self, prediction_results : List[Dict[str, Dict[str, Any]]]) -> float:
    var_name = self.task.task_name
    losses = []

    for pred_dict in prediction_results:
      targets = pred_dict["input"]["gt_cols"]
      outputs = pred_dict["output"]["scores"]

      if var_name not in targets or var_name not in outputs:
        raise ValueError(f"Variable {var_name} not found in targets or outputs. Targets: {list(targets.keys())}. Outputs: {list(outputs.keys())}")

      pred_label = outputs[var_name]
      true_label = targets[var_name]
      prob = pred_label / 5.0
      losses.append(-np.log(prob + 1e-12))

    return float(np.mean(losses)) if losses else 0.0

class F1Loss(LossFunction):
  aliases = ["F1", "f1"]

  @classmethod
  def _registry_keys(cls):
    return ["f1", "F1"]

  def compute_eval_metric(self, prediction_results : List[Dict[str, Dict[str, Any]]]) -> float:
    var_name = self.task.task_name
    y_true = []
    y_pred = []

    for pred_dict in prediction_results:
      targets = pred_dict["input"]["gt_cols"]
      outputs = pred_dict["output"]["scores"]

      if var_name not in targets or var_name not in outputs:
        raise KeyError(
          f"Variable {var_name} not found"
          f"Targets: {list(targets.keys())}, Scores: {list(outputs.keys())}"
        )
      
      y_true.append(targets[var_name])
      y_pred.append(outputs[var_name])

      if len(y_true) == 0:
        return 0.0

    return float(f1_score(y_true=y_true, y_pred=y_pred, average="macro"))
