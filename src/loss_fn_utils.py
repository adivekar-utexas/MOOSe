import json
from abc import ABC, abstractmethod
from typing import List, Dict, Literal
from dotenv import load_dotenv
from morphic import MutableTyped, Registry
from src.llm_utils import LLM, PromptPrediction
from src.tasks_utils import Task
from src.prompt_template_utils import PromptTemplate
from sklearn.metrics import f1_score
import numpy as np

load_dotenv()
"""
Loss Function: A class that handles the reflection of the predictions, gotten from the sample. It is at Task Level.
"""

class LossFunction(MutableTyped, Registry, ABC):
  llm : LLM
  type : Literal['min', 'max']
  task : Task
  reflection : Dict[str, str] | None = None

  def compute_reflection(self, reflection_prompt_template: PromptTemplate) -> Dict[str, str]:
    if self.reflection is not None:
      return self.reflection
    self.reflection = {self.task.task_name: self.__compute_reflection(reflection_prompt_template)}
    return self.reflection

  def __compute_reflection(self, reflection_prompt_template: PromptTemplate) -> str:
    """
    Reflect on this single task's evaluation metric using the LLM.
    """
    eval_text = (
      f"Task: {self.task.task_name}\n"
      f"Task Description: {self.task.task_description}\n"
      f"Task Instruction: {self.task.task_instruction}\n"
      f"Objective: {self.type}\n"
    )

    prompt = reflection_prompt_template.to_str() + "\n## EVAL METRICS TEXT\n" + eval_text
    response = self.llm.call_llm(prompt)
    return response

  @abstractmethod
  def compute_eval_metric(self, predictions: List["PromptPrediction"]) -> float:
    pass

class AccuracyLoss(LossFunction):
  aliases = ["accuracy", "Accuracy"]

  def compute_eval_metric(self, predictions: List["PromptPrediction"]) -> float:
    var_name = self.task.task_name
    acc_scores = []

    for pred in predictions:
      pred_dict = pred.to_dict()
      targets = pred_dict["input"]["target_variables"]
      outputs = pred_dict["output"]["scores"]

      if var_name not in targets or var_name not in outputs:
        raise ValueError(f"Variable {var_name} not found in targets or outputs. Targets: {list(targets.keys())}. Outputs: {list(outputs.keys())}")

      true_label = targets[var_name]
      pred_label = outputs[var_name]
      acc_scores.append(1 if true_label == pred_label else 0)

    return np.mean(acc_scores) if acc_scores else 0.0

class LCELoss(LossFunction):
  aliases = ["lce", "LCE", "CE"]

  def compute_eval_metric(self, predictions : List["PromptPrediction"]) -> float:
    var_name = self.task.task_name
    losses = []

    for pred in predictions:
      pred_dict = pred.to_dict()
      targets = pred_dict["input"]["target_variables"]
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

  def compute_eval_metric(self, predictions : List["PromptPrediction"]) -> float:
    var_name = self.task.task_name
    y_true = []
    y_pred = []

    for preds in predictions:
      pred_dict = preds.to_dict()
      targets = pred_dict["input"]["target_variables"]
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
