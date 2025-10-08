import os
from typing import List, Dict, Union
from lib.utils.llm_utils import LLM, PromptPrediction
from lib.utils.tasks_utils import Task
from lib.utils.textual_loss_utils import TextualFeedback
from lib.utils.prompt_template_utils import PromptTemplate
from lib.utils.data_input import Dataset
from lib.utils.loss_fn_utils import LossFunction
from lib.utils.textgrad_comp_utils import TextGradsComputer, TextGradients

if __name__ == "__main__":
  data_file_path = "../../lib/Data/cleaned_test_df.parquet"

  df = Dataset.of(
    "par",
    file_path=data_file_path,
    target_variables=["fluency", "coherence", "consistency", "relevance"],
    dependent_variables=["machine_summary", "text"]
  )

  evaluation_skeleton = """
Evaluation Prompt for LLM Summary Quality

Evaluates a summary based on multiple criteria with 1–5 scoring.
Your output must be strictly a JSON format like this ->

{{
  "scores": {{
    "task1" : 1|2|3|4|5,
    "task2" : 1|2|3|4|5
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

  # === Prompt Template for Evaluation ===
  eval_prompt_template = PromptTemplate.of(
    "multi",
    skeleton=evaluation_skeleton,
    instruction=instructions,
    tasks=tasks,
  )

  # === LLM ===
  api_key = os.getenv("OPENROUTER_API_KEY")
  llm = LLM.of(
    "openrouter",
    model_name="meta-llama/llama-3.1-8b-instruct",
    api_key=api_key
  )

  # === Predictions ===
  predictions: List[PromptPrediction] = []
  for i in range(25):
    pred = PromptPrediction(eval_prompt_template, df, llm, idx=i)
    predictions.append(pred)

  # === Loss Functions per Task (example: fluency and coherence shown) ===
  reflection_skeleton = """
You are given a dictionary with their accuracy scores between 0 to 1 which were prompted on their said instruction that are mentioned below, your task is to reflect upon their performance on each metric.
Your reflection should be accurate to show whether the instruction underperformed for the said instruction or not. 
Just include your reflection in 2-3 sentences and do not include anything else.
  """

  task_flu = Task("fluency", "1–5, grammar and readability.")
  task_coh = Task("coherence", "1–5, clarity and narrative flow.")
  task_rel = Task("relevance", "1–5, capturing all key points.")
  task_cons = Task("consistency", "1–5, accuracy and factual truth.")

  reflection_prompt_template_flu = PromptTemplate.of(
    "single",
    skeleton=reflection_skeleton,
    instruction=instructions["fluency"],
    task=task_flu,
  )

  reflection_prompt_template_coh = PromptTemplate.of(
    "single",
    skeleton=reflection_skeleton,
    instruction=instructions["coherence"],
    task=task_coh,
  )

  reflection_prompt_template_rel = PromptTemplate.of(
    "single",
    skeleton=reflection_skeleton,
    instruction=instructions["relevance"],
    task=task_rel,
  )

  reflection_prompt_template_cons = PromptTemplate.of(
    "single",
    skeleton=reflection_skeleton,
    instruction=instructions["consistency"],
    task=task_cons,
  )

  flu_loss_fn = LossFunction("max", llm, predictions, reflection_prompt_template_flu, task=task_flu)
  coh_loss_fn = LossFunction("max", llm, predictions, reflection_prompt_template_coh, task=task_coh)
  rel_loss_fn = LossFunction("max", llm, predictions, reflection_prompt_template_rel, task=task_rel)
  cons_loss_fn = LossFunction("max", llm, predictions, reflection_prompt_template_cons, task=task_cons)

  loss_fns: Dict[Task, LossFunction] = {
    task_flu: flu_loss_fn,
    task_coh: coh_loss_fn,
    task_rel: rel_loss_fn,
    task_cons: cons_loss_fn,
  }

  # === Textual Feedback objects ===
  textual_feedbacks: List[TextualFeedback] = []
  for pred in predictions:
    feedback = TextualFeedback.of(
      "text-f",
      prompt_template=eval_prompt_template,
      prediction=pred,
      loss_fns=loss_fns,
    )
    textual_feedbacks.append(feedback)

  # === Instruction Gradient Improvement Prompt ===
  gradient_skeleton = """
You are given task-level reflections and scores for a prompt's performance across multiple tasks.
Your job is to recommend **how to improve the instructions** for each task, given the issues reflected.

Return ONLY a valid JSON object in this format:
{
  "task_name_1": "Recommendation for improvement 1",
  "task_name_2": "Recommendation for improvement 2",
  ...
}

DO NOT add explanations or prose outside the JSON.
  """

  gradient_prompt_template = PromptTemplate.of(
    "multiple",
    skeleton=gradient_skeleton,
    instruction=instructions,
    tasks=tasks  # arbitrary task to fit the template API; skeleton carries the intent
  )

  # === Textual Gradient Computation ===
  tg = TextGradsComputer.of(
    "tg-c",
    prompt_template=gradient_prompt_template,
    textual_feedbacks=textual_feedbacks,
    llm=llm
  )

  print("\n================= GRADIENT RECOMMENDATIONS =================")
  for task_name, reco in tg.grads.items():
    print(f"{task_name}: {reco}")

  text_grads = TextGradients.of(
    "tg",
    textual_feedbacks=textual_feedbacks,
    history=[],
    k=3
  )

  text_grads.push_element(tg)

  print(text_grads.get_top_k_str())