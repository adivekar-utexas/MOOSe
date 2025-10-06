import os

from abc import ABC, abstractmethod
from morphic import Registry, Typed
from typing import Dict, Union, List
from lib.utils.data_input import Dataset
from lib.utils.llm_utils import PromptPrediction, LLM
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

  predictions: List[PromptPrediction] = []
  for i in range(20):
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

  flu_loss_fn = LossFunction("max", llm, predictions,
                             reflection_prompt_template, task=task_flu)
  coh_loss_fn = LossFunction("max", llm, predictions,
                             reflection_prompt_template_coh, task=task_coh)
  # print(f"{flu_loss_fn.task.task_name} -> {flu_loss_fn.evals}")
  # print(f"Coherence: {coh_loss_fn.task.task_name} -> {coh_loss_fn.evals}")
  #
  # print(f"{flu_loss_fn.task.task_name} -> {flu_loss_fn.reflection}")
  # print(f"{coh_loss_fn.task.task_name} -> {coh_loss_fn.reflection}")

  loss_fns : Dict[Task, LossFunction] = {
    task_flu: flu_loss_fn,
    task_coh: coh_loss_fn,
  }

  i = 0
  textual_feedbacks : List[TextualFeedback] = []
  for prediction in predictions:
    feedback = TextualFeedback.of(
      "text-f",
      prompt_template=prompt,
      prediction=prediction,
      loss_fns=loss_fns,
    )
    textual_feedbacks.append(feedback)
    print(f"==================== Sample {i + 1} ======================\n")
    i += 1
    print(f"Prediction -> {prediction}")
    print(f"evals -> {feedback.scores}")
    print(f"Reflections -> {feedback.reflections}")
    print("\n\n")