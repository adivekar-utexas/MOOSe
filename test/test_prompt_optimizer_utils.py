import os, pytest
from typing import List, Dict, Any
from src.data_input import Dataset
from src.llm_utils import PromptPrediction, LLM
from src.loss_fn_utils import LossFunction
from src.prompt_trajectory import PromptTrajectory
from src.textual_loss_utils import TextualFeedback
from src.textgrad_utils import TextGradsComputer, TextGradients
from src.prompt_optimizer_utils import PromptOptimizer
from src.prompt_template_utils import PromptTemplate, UniObjectivePromptTemplate
from src.tasks_utils import Task

@pytest.mark.integration
def test_prompt_optimizer():
  data_file_path = "../expt/summeval/cleaned_test_df.parquet"

  df = Dataset.of(
    "par",
    file_path=data_file_path,
    target_variables=["fluency", "coherence", "consistency", "relevance"],
    dependent_variables=["machine_summary", "text"]
  )

  # === Evaluation Skeleton & Tasks ===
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

  task_flu = Task(task_name="fluency", task_description="1–5, grammar and readability.", task_instruction= "Check grammar, clarity, and readability.")
  task_coh = Task(task_name="coherence", task_description="1–5, clarity and narrative flow.", task_instruction="Assess the logical flow and connectedness of sentences.")
  task_rel = Task(task_name="relevance", task_description="1–5, capturing all key points.", task_instruction="Focus on capturing all key points and essential information.")
  task_cons = Task(task_name="consistency", task_description="1–5, accuracy and factual truth.", task_instruction="Evaluate the factual correctness of the summary.")

  tasks = [task_flu, task_coh, task_rel, task_cons]

  instructions = {
    task.task_name : task.task_description for task in tasks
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
    api_key=api_key, temperature=0.2,
  )

  # ---------- Predictions ---------- #
  predictions: List[PromptPrediction] = []
  for i in range(25):
    sample_input: Dict[str, Any] = df[i]
    pred = PromptPrediction(input=sample_input)
    predictions.append(pred)

  # Run the batch LLM calls
  llm.call_llm_batch(eval_prompt_template, predictions)

  # === Reflection Prompt Templates & Loss Functions ===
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
    task=str(task_flu)
  )

  reflection_prompt_coh = PromptTemplate.of(
    "single",
    skeleton=reflection_skeleton,
    instruction=instructions["coherence"],
    task=str(task_coh)
  )

  reflection_prompt_rel = PromptTemplate.of(
    "single",
    skeleton=reflection_skeleton,
    instruction=instructions["relevance"],
    task=str(task_rel)
  )

  reflection_prompt_cons = PromptTemplate.of(
    "single",
    skeleton=reflection_skeleton,
    instruction=instructions["consistency"],
    task=str(task_cons)
  )

  reflection_prompt_templates : Dict[Task, PromptTemplate] = {
    task_flu: reflection_prompt_flu,
    task_coh: reflection_prompt_coh,
    task_rel: reflection_prompt_rel,
    task_cons: reflection_prompt_cons,
  }

  # ---------- Loss Function Instances ---------- #
  flu_acc_loss = LossFunction.of(
    "accuracy",
    type="max",
    llm=llm,
    task=task_flu
  )

  coh_acc_loss = LossFunction.of(
    "accuracy",
    type="max",
    llm=llm,
    task=task_coh
  )

  rel_acc_loss = LossFunction.of(
    "accuracy",
    type="max",
    llm=llm,
    task=task_rel
  )

  cons_acc_loss = LossFunction.of(
    "accuracy",
    type="max",
    llm=llm,
    task=task_cons
  )

  loss_fns: Dict[Task, LossFunction] = {
    task_flu: flu_acc_loss,
    task_coh: coh_acc_loss,
    task_rel: rel_acc_loss,
    task_cons: cons_acc_loss,
  }

  # === Textual Feedback objects ===
  textual_feedbacks: List[TextualFeedback] = [
    TextualFeedback.of(
      task_prompt_template=eval_prompt_template,
      prediction=pred,
      loss_fns=loss_fns,
    )
    for pred in predictions
  ]

  # === Gradient Computation ===
  gradient_skeleton: str = """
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
    tasks=tasks
  )

  tg_computer = TextGradsComputer.of(
    prompt_template=gradient_prompt_template,
    llm=llm
  )

  gradients = tg_computer.compute_gradients(textual_feedbacks=textual_feedbacks, reflection_prompt_templates=reflection_prompt_templates)
  top_k : PromptTrajectory = PromptTrajectory(k=3)

  text_grads = TextGradients.of(
    history=[],
    top_k=top_k,
  )
  text_grads.push_element(tg_computer, textual_feedbacks=textual_feedbacks)

  print("\n================= TOP-K =================")
  print(text_grads.get_top_k_str())

  # === Prompt Optimizer Test ===
  print("\n================= PROMPT OPTIMIZER TEST =================")
  meta_prompt_instruction: str = f'''
  Generate improved instructions in JSON format.
  Use the exact task names from this list: {', '.join([t.task_name for t in tasks])}
  {{
    "instructions" : {{
      "task1" : "improved instruction",
      "task2" : "improved instruction"
      ...  
    }}
  }}
    '''

  meta_prompt_template = UniObjectivePromptTemplate(
    skeleton="You are a meta-optimizer. Given top-k previous instructions, generate improved ones. Only adhere to the output format given to you and do not contain anything else.",
    instruction=meta_prompt_instruction,
    task="meta-optimization"
  )

  optimizer = PromptOptimizer(meta_prompt_template=meta_prompt_template, llm=llm,
                              skeleton=evaluation_skeleton)

  updated_prompt: PromptTemplate = optimizer.optimize(text_grads)
  print("Generated Prompt Template:")
  print(updated_prompt.to_str())

  ## ------- Assertion ---------
  assert isinstance(updated_prompt, PromptTemplate)
  assert set(updated_prompt.tasks) == set(tasks), f"Task mismatch:\nExpected: {updated_prompt.task_names}\nGot: {tasks}"
  assert updated_prompt.skeleton is not None
  assert updated_prompt.instruction is not None

if __name__ == "__main__":
  test_prompt_optimizer()
