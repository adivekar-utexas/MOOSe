import os
from dotenv import load_dotenv
from typing import List, Dict, Any
from src.llm_utils import LLM, PromptPrediction
from src.data_input import Dataset
from src.tasks_utils import Task
from src.prompt_template_utils import PromptTemplate
from src.loss_fn_utils import LossFunction

def test_end_to_end_loss_fn_pipeline():
  """Full integration test for LLM evaluation + Accuracy / LCE / F1 Loss + Reflection."""
  load_dotenv("_env")

  # ---------- Dataset ---------- #
  data_file_path = "../expt/summeval/cleaned_test_df.parquet"
  df = Dataset.of(
    "parquet",
    file_path=data_file_path,
    target_variables=["fluency", "coherence", "consistency", "relevance"],
    dependent_variables=["machine_summary", "text"]
  )

  samples = df.head(5)
  assert len(samples) > 0, "Dataset returned empty sample."

  # ---------- Prompt Template ---------- #
  evaluation_skeleton = """
Evaluation Prompt for LLM Summary Quality

Evaluates a summary based on multiple criteria with 1–5 scoring.
Your output must be strictly a JSON format like this ->

{
  "scores": {
    "task1" : 1|2|3|4|5,
    "task2" : 1|2|3|4|5
  }
}

Do NOT include any other component other than the JSON format, no explanation.
  """

  rel_task = Task(task_name="relevance", task_description="1–5, capturing all key points.", task_instruction="Focus on capturing all key points and essential information.")
  cons_task = Task(task_name="consistency", task_description="1–5, accuracy and factual truth.", task_instruction="Evaluate the factual correctness of the summary.")
  coh_task = Task(task_name="coherence", task_description="1–5, clarity and narrative flow.", task_instruction="Assess the logical flow and connectedness of sentences.")
  flu_task = Task(task_name="fluency", task_description="1–5, grammar and readability.", task_instruction="Check grammar, clarity, and readability.")

  tasks = [rel_task, cons_task, coh_task, flu_task]

  instructions = {task.task_name: task.task_instruction for task in tasks}

  prompt = PromptTemplate.of(
    "multi",
    skeleton=evaluation_skeleton,
    instruction=instructions,
    tasks=tasks
  )

  # ---------- LLM ---------- #
  api_key = os.getenv("OPENROUTER_API_KEY")
  llm = LLM.of(
    "openrouter",
    model_name="meta-llama/llama-3.1-8b-instruct",
    api_key=api_key,
    temperature=0.3,
  )
  assert llm is not None, "LLM initialization failed."

  # ---------- Predictions ---------- #
  predictions: List[PromptPrediction] = []
  for i in range(5):
    sample_input: Dict[str, Any] = df[i]
    pred = PromptPrediction(input=sample_input)
    predictions.append(pred)

  # Run the batch LLM calls
  llm.call_llm_batch(prompt, predictions)

  # ---------- Reflection Prompt ---------- #
  reflection_skeleton = """
You are given the evaluation results for a specific metric (Accuracy, Log Cross-Entropy Loss, or F1 Score) for a task. 
Your job is to reflect on the model's performance for this metric and the associated instruction.

- If the metric is **Accuracy** or **F1 Score**, higher values indicate better performance. 
- If the metric is **Log Cross-Entropy Loss (LCE)**, lower values indicate better performance.

Write 2–3 sentences reflecting on how well the instruction performed for this metric.
Focus only on the metric's value and its implication for performance — do not explain what the metric is or add any extra commentary.
Do not include JSON, bullet points, or any other formatting beyond plain sentences.
"""


  reflection_prompt_flu = PromptTemplate.of(
    "single",
    skeleton=reflection_skeleton,
    instruction=instructions["fluency"],
    task=str(flu_task)
  )

  reflection_prompt_coh = PromptTemplate.of(
    "single",
    skeleton=reflection_skeleton,
    instruction=instructions["coherence"],
    task=str(coh_task)
  )

  # ---------- Loss Function Instances ---------- #
  flu_acc_loss = LossFunction.of(
    "accuracy",
    type="max",
    llm=llm,
    task=flu_task
  )

  coh_lce_loss = LossFunction.of(
    "lce",
    type="min",
    llm=llm,
    task=coh_task
  )

  flu_f1_loss = LossFunction.of(
    "f1",
    type="max",
    llm=llm,
    task=flu_task
  )

  # ---------- Metric Computation ---------- #
  flu_acc_val = flu_acc_loss.compute_eval_metric(predictions)
  coh_lce_val = coh_lce_loss.compute_eval_metric(predictions)
  flu_f1_val = flu_f1_loss.compute_eval_metric(predictions)

  # ---------- Reflection ---------- #
  flu_acc_reflect = flu_acc_loss.compute_reflection(reflection_prompt_template=reflection_prompt_flu,)
  coh_lce_reflect = coh_lce_loss.compute_reflection(reflection_prompt_template=reflection_prompt_coh,)
  flu_f1_reflect = flu_f1_loss.compute_reflection(reflection_prompt_template=reflection_prompt_flu,)

  # ---------- Assertions ---------- #
  assert isinstance(flu_acc_val, float)
  assert isinstance(coh_lce_val, float)
  assert isinstance(flu_f1_val, float)

  assert isinstance(flu_acc_reflect, dict)
  assert isinstance(coh_lce_reflect, dict)
  assert isinstance(flu_f1_reflect, dict)

  print("\n--- METRICS ---")
  print(f"Fluency Accuracy: {flu_acc_val}")
  print(f"Coherence LCE Loss: {coh_lce_val}")
  print(f"Fluency F1 Score: {flu_f1_val}")

  print("\n--- REFLECTIONS ---")
  print(f"Fluency Accuracy Reflection: {flu_acc_reflect}")
  print(f"Coherence LCE Reflection: {coh_lce_reflect}")
  print(f"Fluency F1 Reflection: {flu_f1_reflect}")