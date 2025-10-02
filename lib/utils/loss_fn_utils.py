import os, json
from json import JSONDecodeError
from typing import List, Dict, Union, Literal
from abc import ABC, abstractmethod
from dotenv import load_dotenv
from morphic.registry import Registry
from lib.utils.llm_utils import LLM, PromptPrediction
from lib.utils.data_input import Dataset
from lib.utils.tasks_utils import Task
from lib.utils.prompt_template_utils import PromptTemplate
import numpy as np

load_dotenv()
"""
Metric: Cross-entropy loss or Accuracy or any metric to compare between 2 prompts.
Loss Function: A class that handles the reflection of the predictions, gotten from the sample.
"""

class LossFunction(Registry):
  def __init__(self, type: Literal['max', 'min'], llm: LLM, predictions: List[PromptPrediction], reflection_prompt_template: PromptTemplate):
    self.llm : LLM = llm
    self.type : Literal['max', 'min'] = type
    self.predictions : list[PromptPrediction] = predictions
    self.evals : Dict[str, float] = self.compute_eval_metric()
    self.reflection : Dict[str, str] = self.compute_reflection(reflection_prompt_template)

  def compute_eval_metric(self) -> Dict[str, float]:
    """
    If self.type == "max", then calculate Accuracy else calculate Cross-Entropy Loss.
    """
    ## Collect ground_truths and predicted_scores per variable
    results = {}

    ## Initialize per-variable lists
    variables = list(self.predictions[0].to_dict()["input"]["target_variables"])
    for var in variables: results[var] = []

    for preds in self.predictions:
      pred_dict = preds.to_dict()
      target_vars = pred_dict["input"]["target_variables"]
      scores = pred_dict["output"]["scores"]

      for var, true_label in target_vars.items():
        if var not in scores:
          raise KeyError(f"Variable {var} not found in scores output. Available variables: {list(scores.keys())}")

        if self.type == "max":
          pred_label = scores[var]
          acc = 1.0 if pred_label == true_label else 0.0
          results[var].append(acc)

        else:
          prob = scores[var] / 5.0
          loss = -np.log(prob + 1e-12)
          results[var].append(loss)
    ## Aggregate per variable
    final = {var: float(np.mean(vals)) for var, vals in results.items()}
    return final

  def compute_reflection(self, prompt_template : PromptTemplate) -> Dict[str, str]:
    evals_text = [f"{k} : {v}\n" for k, v in self.evals.items()]

    prompt = prompt_template.to_str() + "\n" + "##EVAL METRICS TEXT\n" + "\n".join(evals_text)
    print("\n\n", prompt, "\n\n")

    response = self.llm.call_llm(prompt)

    try:
      start = response.find("{")
      end = response.rfind("}") + 1
      if start == -1 or end == 0:
        raise ValueError("No JSON object detected in LLM response.")

      json_str = response[start:end]
      loads = json.loads(json_str)

    except json.JSONDecodeError as e:
      raise ValueError(
        f"Invalid JSON from LLM: {e}\nExtracted string:\n{json_str}")

    return loads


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
      "relevance" : 1|2|3|4|5,
      "consistency" : 1|2|3|4|5,
      "fluency" : 1|2|3|4|5,
      "coherence" : 1|2|3|4|5,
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
  for sample in samples:
    prediction = PromptPrediction(prompt, sample, llm)
    predictions.append(prediction)

  # pred_sample = predictions[0].to_dict()
  # for k, v in pred_sample.items():
  #   print(f"{k}: {v}\n")

  reflection_skeleton = """
You are given a dictionary with their accuracy scores between 0 to 1 which were prompted on their said instruction that are mentioned below, your task is to reflect upon their performance on each metric.
Your reflection should be accurate to show whether the instruction underperformed for the said instruction or not.
Your output should be a JSON format like this ->

{{
  reflections: {{
    "metric_1_from_dict" : reflection,
    "metric_2_from_dict" : reflection,
    ... 
  }}
}}
"""
  reflection_prompt_template = PromptTemplate.of(
    "multi",
    skeleton=reflection_skeleton,
    instruction=instructions,
    tasks=tasks,
  )

  loss_fn = LossFunction("max", llm, predictions, reflection_prompt_template)
  print(loss_fn.evals)

  print(loss_fn.reflection)
  for k, v in loss_fn.reflection["reflections"].items():
    print(f"{k}: {v}\n")