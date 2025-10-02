import os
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
  def __init__(self, type: Literal['max', 'min'], llm: LLM, ):
    self.llm = llm
    self.type = type

  def compute_eval_metric(self, predictions: List[PromptPrediction]) -> Dict[str, float]:
    """
    If self.type == "max", then calculate Accuracy else calculate Cross-Entropy Loss.
    """
    ## Collect ground_truths and predicted_scores per variable
    results = {}

    ## Initialize per-variable lists
    variables = list(predictions[0].to_dict()["input"]["target_variables"])
    for var in variables: results[var] = []

    for preds in predictions:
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

if __name__ == "__main__":
  data_file_path = "../Data/cleaned_test_df.parquet"

  df = Dataset.of(
    "par",
    file_path=data_file_path,
    target_variables=["fluency", "coherence"],
    dependent_variables=["machine_summary", "text"]
  )

  samples = df.head(30)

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

  loss_fn = LossFunction("max", llm)

  eval_metrics = loss_fn.compute_eval_metric(predictions)
  print(eval_metrics)