import os
from typing import List, Dict, Union, Literal
from dotenv import load_dotenv
from morphic.registry import Registry
from lib.utils.llm_utils import LLM, PromptPrediction
from lib.utils.data_input import Dataset
from lib.utils.tasks_utils import Task
from lib.utils.prompt_template_utils import PromptTemplate
import numpy as np

load_dotenv()
"""
Loss Function: A class that handles the reflection of the predictions, gotten from the sample. It is at Task Level.
"""

class LossFunction(Registry):
  def __init__(self, type: Literal['max', 'min'], llm : LLM, predictions: List[PromptPrediction], reflection_prompt_template: PromptTemplate, task: Task) -> None:
    self.llm : LLM = llm
    self.type : Literal['min', 'max'] = type
    self.predictions : List[PromptPrediction] = predictions
    self.reflection_prompt_template : PromptTemplate = reflection_prompt_template
    self.task : Task = task

    self.evals : float = self.compute_eval_metric()
    reflection_resp = self.compute_reflection()
    self.reflection : Dict[str, str] = {self.task.task_name : reflection_resp}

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

  def compute_reflection(self) -> str:
    '''
    Reflect on this single task's evaluation metric using the LLM.
    '''
    eval_text = (
      f"Task: {self.task.task_name} \n"
      # f"Task Description: {self.task.task_description} \n"
      f"Task Type: {self.type} \n"
      f"Task Evaluation: {self.evals} \n"
    )
    prompt = self.reflection_prompt_template.to_str() + "\n##EVAL METRICS TEXT\n" + eval_text

    response = self.llm.call_llm(prompt)

    # try:
    #   start = response.find('{')
    #   end = response.rfind('}') + 1
    #   if start == -1 or end == 0:
    #     raise ValueError("No JSON object detected in response.")
    #
    #   json_str = response[start:end]
    #   loads = json.loads(json_str)
    # except json.JSONDecodeError:
    #   raise ValueError(f"Invalid JSON from LLM: {e}\nExtracted string:\n{json_str}")

    return response


if __name__ == "__main__":
  data_file_path = "../Data/cleaned_test_df.parquet"

  df = Dataset.of(
    "par",
    file_path=data_file_path,
    target_variables=["fluency", "coherence", "consistency", "relevance"],
    dependent_variables=["machine_summary", "text"]
  )

  samples = df.head(10)

  evaluation_skeleton = """
  Evaluation Prompt for LLM Summary Quality

  Evaluates a summary based on multiple criteria with 1–5 scoring.
  Your output must be strictly a JSON format like this ->

  {{
    "scores": {{
      "task1" : 1|2|3|4|5,
      "task2" : 1|2|3|4|5,
    }}
  }}

  Do NOT include any other component other than the JSON format, no explanation.
    """

  tasks = [
    Task("relevance", "1–5, capturing all key points."),
    Task("consistency", "1–5, accuracy and factual truth."),
    Task("coherence", "1–5, clarity and narrative flow."),
    Task("fluency", "1–5, grammar and readability.")
  ]

  instructions = {
    "relevance": "Focus on capturing all key points and essential information.",
    "consistency": "Evaluate the factual correctness of the summary.",
    "coherence": "Assess the logical flow and connectedness of sentences.",
    "fluency": "Check grammar, clarity, and readability."
  }

  prompt = PromptTemplate.of(
    "multi",
    skeleton=evaluation_skeleton,
    instruction=instructions,
    tasks=tasks,
  )

  api_key = os.getenv("OPENROUTER_API_KEY")
  llm = LLM.of(
    "openrouter",
    model_name="meta-llama/llama-3.1-8b-instruct",
    api_key=api_key
  )

  predictions : List[PromptPrediction] = []
  for i in range(10):
    prediction = PromptPrediction(prompt, df, llm, idx=i)
    predictions.append(prediction)

  # pred_sample = predictions[0].to_dict()
  # for k, v in pred_sample.items():
  #   print(f"{k}: {v}\n")

  reflection_skeleton = """
You are given a dictionary with their accuracy scores between 0 to 1 which were prompted on their said instruction that are mentioned below, your task is to reflect upon their performance on each metric.
Your reflection should be accurate to show whether the instruction underperformed for the said instruction or not. 
Just include your reflection in 2-3 sentences and do not include anything else.
"""

  task_flu = Task("fluency", "1–5, grammar and readability.")
  task_coh = Task("coherence", "1–5, clarity and narrative flow.")
  reflection_prompt_template = PromptTemplate.of(
    "single",
    skeleton=reflection_skeleton,
    instruction=instructions["fluency"],
    task=task_flu,
  )

  reflection_prompt_template_coh = PromptTemplate.of(
    "single",
    skeleton=reflection_prompt_template,
    instruction=instructions["coherence"],
    task=task_coh,
  )

  flu_loss_fn = LossFunction("max", llm, predictions, reflection_prompt_template, task=task_flu)
  coh_loss_fn = LossFunction("max", llm, predictions, reflection_prompt_template_coh, task=task_coh)
  print(f"{flu_loss_fn.task.task_name} -> {flu_loss_fn.evals}")
  print(f"Coherence: {coh_loss_fn.task.task_name} -> {coh_loss_fn.evals}")

  print(f"{flu_loss_fn.task.task_name} -> {flu_loss_fn.reflection}")
  print(f"{coh_loss_fn.task.task_name} -> {coh_loss_fn.reflection}")