import os
from dotenv import load_dotenv
from typing import List, Dict, Any
from src.llm_utils import LLM, PromptPrediction
from src.data_input import Dataset
from src.tasks_utils import Task
from src.prompt_template_utils import PromptTemplate
from src.loss_fn_utils import LossFunction


def test_end_to_end_pipeline():
  """Full integration test for LLM evaluation + reflection pipeline."""
  load_dotenv()

  # ---------- Dataset ---------- #
  data_file_path = "../expt/cleaned_test_df.parquet"
  df = Dataset.of(
    "par",
    file_path=data_file_path,
    target_variables=["fluency", "coherence", "consistency", "relevance"],
    dependent_variables=["machine_summary", "text"]
  )

  samples = df.head(10)
  assert len(samples) > 0, "Dataset returned empty sample."

  # ---------- Prompt Template ---------- #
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
    Task(task_name="relevance", task_description="1–5, capturing all key points."),
    Task(task_name="consistency", task_description="1–5, accuracy and factual truth."),
    Task(task_name="coherence", task_description="1–5, clarity and narrative flow."),
    Task(task_name="fluency", task_description="1–5, grammar and readability.")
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

  # ---------- LLM ---------- #
  api_key = os.getenv("OPENROUTER_API_KEY")
  llm = LLM.of(
    "openrouter",
    model_name="meta-llama/llama-3.1-8b-instruct",
    api_key=api_key,
    temperature=0.3,
    top_p=1.0,
  )
  assert llm is not None, "LLM initialization failed."

  # ---------- Predictions ---------- #
  predictions: List[PromptPrediction] = []
  for i in range(10):
    input: Dict[str, Any] = df[i]
    prediction = PromptPrediction(prompt_template=prompt, input=input, llm=llm)
    predictions.append(prediction)

  assert len(predictions) == 10

  # ---------- Reflection ---------- #
  reflection_skeleton = """
  You are given a dictionary with their accuracy scores between 0 to 1 which were prompted on their said instruction that are mentioned below, your task is to reflect upon their performance on each metric.
  Your reflection should be accurate to show whether the instruction underperformed for the said instruction or not.
  Just include your reflection in 2-3 sentences and do not include anything else.
  """

  task_flu = Task(task_name="fluency", task_description="1–5, grammar and readability.")
  task_coh = Task(task_name="coherence", task_description="1–5, clarity and narrative flow.")

  reflection_prompt_template = PromptTemplate.of(
    "single",
    skeleton=reflection_skeleton,
    instruction=instructions["fluency"],
    task=str(task_flu),
  )

  reflection_prompt_template_coh = PromptTemplate.of(
    "single",
    skeleton=reflection_skeleton,
    instruction=instructions["coherence"],
    task=str(task_coh),
  )

  flu_loss_fn = LossFunction(
    type="max",
    llm=llm,
    predictions=predictions,
    reflection_prompt_template=reflection_prompt_template,
    task=task_flu,
  )

  coh_loss_fn = LossFunction(
    type="max",
    llm=llm,
    predictions=predictions,
    reflection_prompt_template=reflection_prompt_template_coh,
    task=task_coh,
  )

  flu_eval = flu_loss_fn.compute_eval_metric()
  coh_eval = coh_loss_fn.compute_eval_metric()

  flu_reflect = flu_loss_fn.compute_reflection()
  coh_reflect = coh_loss_fn.compute_reflection()

  print(f"{flu_loss_fn.task.task_name} -> {flu_eval}")
  print(f"{coh_loss_fn.task.task_name} -> {coh_eval}")
  print(f"{flu_loss_fn.task.task_name} -> {flu_reflect}")
  print(f"{coh_loss_fn.task.task_name} -> {coh_reflect}")

  # ---------- Assertions ---------- #
  assert flu_eval is not None
  assert coh_eval is not None
  assert isinstance(flu_reflect, dict)
  assert isinstance(coh_reflect, dict)


# ---------- Manual Run Entry ---------- #
if __name__ == "__main__":
    test_end_to_end_pipeline()
