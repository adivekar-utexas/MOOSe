import os
from typing import List, Dict
from src.data_input import Dataset
from src.llm_utils import PromptPrediction, LLM
from src.loss_fn_utils import LossFunction
from src.textual_loss_utils import TextualFeedback
from src.textgrad_utils import TextGradsComputer, TextGradients
from src.prompt_optimizer_utils import PromptOptimizer
from src.prompt_template_utils import PromptTemplate, UniObjectivePromptTemplate
from src.tasks_utils import Task

@pytest.mark.integration
def test_prompt_optimizer():
  data_file_path = "../expt/cleaned_test_df.parquet"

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

  task_flu = Task(task_name="fluency", task_description="1–5, grammar and readability.")
  task_coh = Task(task_name="coherence", task_description="1–5, clarity and narrative flow.")
  task_rel = Task(task_name="relevance", task_description="1–5, capturing all key points.")
  task_cons = Task(task_name="consistency", task_description="1–5, accuracy and factual truth.")

  tasks = [task_flu, task_coh, task_rel, task_cons]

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
  for i in range(20):  # fewer for test speed
    pred = PromptPrediction(eval_prompt_template, df, llm, idx=i)
    predictions.append(pred)

  # === Loss Functions ===


  reflection_skeleton: str = """
    You are given a dictionary with their accuracy scores between 0 to 1 which were prompted on their said instruction that are mentioned below, your task is to reflect upon their performance on each metric.
    Your reflection should be accurate to show whether the instruction underperformed for the said instruction or not. 
    Just include your reflection in 2-3 sentences and do not include anything else.
      """

  reflection_prompt_template_flu = PromptTemplate.of(
    "single", skeleton=reflection_skeleton,
    instruction=instructions["fluency"], task=task_flu,
  )
  reflection_prompt_template_coh = PromptTemplate.of(
    "single", skeleton=reflection_skeleton,
    instruction=instructions["coherence"], task=task_coh,
  )
  reflection_prompt_template_rel = PromptTemplate.of(
    "single", skeleton=reflection_skeleton,
    instruction=instructions["relevance"], task=task_rel,
  )
  reflection_prompt_template_cons = PromptTemplate.of(
    "single", skeleton=reflection_skeleton,
    instruction=instructions["consistency"], task=task_cons,
  )

  flu_loss_fn = LossFunction(type="max", llm=llm, predictions=predictions,
                            reflection_prompt_template=reflection_prompt_template_flu, task=task_flu)
  coh_loss_fn = LossFunction(type="max", llm=llm, predictions=predictions,
                            reflection_prompt_template=reflection_prompt_template_coh, task=task_coh)
  rel_loss_fn = LossFunction(type="max", llm=llm, predictions=predictions,
                             reflection_prompt_template=reflection_prompt_template_rel, task=task_rel)
  cons_loss_fn = LossFunction(type="max", llm=llm, predictions=predictions,
                             reflection_prompt_template=reflection_prompt_template_cons, task=task_cons)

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
    "tg-c",
    prompt_template=gradient_prompt_template,
    textual_feedbacks=textual_feedbacks,
    llm=llm
  )

  text_grads = TextGradients.of(
    "tg",
    textual_feedbacks=textual_feedbacks,
    history=[{t: instructions[t.task_name] for t in tasks}],
    # history[0] maps Task→instr
    k=3
  )
  text_grads.push_element(tg_computer)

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

  optimizer = PromptOptimizer(meta_prompt_template, llm,
                              skeleton=evaluation_skeleton)

  updated_prompt: PromptTemplate = optimizer.get_updated_prompt(text_grads)
  print("Generated Prompt Template:")
  print(updated_prompt.to_str())

  ## ------- Assertion ---------
  assert isinstance(updated_prompt, PromptTemplate)
  assert updated_prompt.task_names == tasks
  assert updated_prompt.skeleton is not None
  assert updated_prompt.instruction is not None

if __name__ == "__main__":
  pass
