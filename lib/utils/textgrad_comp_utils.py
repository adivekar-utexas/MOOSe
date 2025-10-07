## Textual Gradient computer should contain a list of PromptPredictions as a parameter
import json, os
from morphic import Registry, Typed
from typing import List, Dict, Union
from lib.utils.llm_utils import LLM, PromptPrediction
from lib.utils.tasks_utils import Task
from lib.utils.textual_loss_utils import TextualFeedback
from lib.utils.data_input import Dataset
from lib.utils.prompt_template_utils import PromptTemplate, UniObjectivePromptTemplate, MultiObjectivePromptTemplate
from lib.utils.loss_fn_utils import LossFunction
from lib.utils.helper.top_k_heap import TopKHeap, TopKHeapElement


class TextGradsComputer(Registry):
  aliases = ["grad-c", "tg-c"]

  def __init__(self, prompt_template: PromptTemplate, textual_feedbacks: List[TextualFeedback], llm: LLM):
    self.prompt_template : PromptTemplate = prompt_template
    self.textual_feedbacks  : List[TextualFeedback] = textual_feedbacks
    self.llm : LLM = llm
    self.predictions : List[PromptPrediction] = self._get_predictions()
    self.tasks : List[Task] = self._get_tasks()
    self.reflections : Dict[str, str] = self.textual_feedbacks[0].reflections
    self.scores : Dict[str, float] = self.textual_feedbacks[0].scores
    self.grads : Dict[str, str] = self.compute_gradients()

  def _get_tasks(self) -> List[Task]:
    tasks: List[Task] = []
    sample_text_feedback = self.textual_feedbacks[0]
    sample_loss_fn = sample_text_feedback.loss_fns
    for task, _ in sample_loss_fn.items():
      tasks.append(task)

    return tasks

  def _get_predictions(self) -> List[PromptPrediction]:
    predictions: List[PromptPrediction] = []
    for feedback in self.textual_feedbacks:
      predictions.append(feedback.prediction)
    return predictions

  def compute_gradients(self) -> Dict[str, str]:
    reflection_lines : List[str] = []
    for task_name, reflection_text in self.reflections.items():
      score_val = self.scores[task_name] if task_name in self.scores else None
      score_str = f"score: {score_val:.4f}" if score_val is not None else ""
      reflection_lines.append(f"{task_name} : {reflection_text}, " + score_str)

    reflection_block = "\n".join(reflection_lines)
    prompt : str = self.prompt_template.to_str()
    prompt = prompt + "\n### Reflections and Scores\n" + reflection_block

    resp = self.llm.call_llm(prompt)

    start = resp.find("{")
    end = resp.rfind("}") + 1
    if start == -1 and end == 0:
      raise ValueError(f"No JSON detected in LLM Response:\n {resp}")

    json_str = resp[start:end]
    try: gradients = json.loads(json_str)
    except json.JSONDecodeError as e:
      raise ValueError(f"Failed to decode JSON response:\n {json_str}")

    return gradients

class TextGradients(Registry):
  aliases = ["grad", "tg"]
  def __init__(self, textual_feedbacks: List[TextualFeedback], history: List[Dict[Task, str]], k: Union[int, None]): # top_k_prev_prompts: TopKHeap):
    self.history : List[Dict[Task, str]] = history                      ## History of all the instructions across epochs
    self.k : Union[int, None] = k if k is not None else 10
    self.top_k : TopKHeap = TopKHeap(k)

  def push_element(self, text_grad_computer: TextGradsComputer) -> None:
    prompt_template = text_grad_computer.prompt_template

    if isinstance(prompt_template, UniObjectivePromptTemplate):
      instruction : str = prompt_template.instruction

    elif isinstance(prompt_template, MultiObjectivePromptTemplate):
      instruction : Dict[str, str] = prompt_template.instruction

    else:
      raise TypeError(f"Unknown prompt template type: {type(prompt_template)}")

    element = TopKHeapElement(
      instructions=instruction,
      grads=text_grad_computer.grads,
      scores=text_grad_computer.scores,
      loss_fns=text_grad_computer.textual_feedbacks[0].loss_fns,
    )

    self.top_k.push(element)
    return

  def get_top_k_list(self) -> List[TopKHeapElement]:
    return self.top_k.get_topk()

  def get_top_k_str(self) -> str:
    """
    Returns a formatted string of the top k elements.
    """
    elements = self.get_top_k_list()
    formatted_elements = []

    for idx, ele in enumerate(elements, start=1):
      # Format instruction can be str or dict
      if isinstance(ele.instructions, dict):
        instr_str = "\n".join(f"{k} : {v}" for k, v, in ele.instructions.items())
      else: instr_str = str(ele.instructions)

      grads_str = "\n".join(f"{k} : {v}" for k, v in ele.grads.items())
      scores_str = "\n".join(f"{k} : {v}" for k, v in ele.scores.items())

      formatted_element = (
        f"Ele {idx}:\n"
        f"## Instruction\n {instr_str}\n\n"
        f"## Grads\n {grads_str}\n\n"
        f"## Scores\n {scores_str}\n\n"
      )

      formatted_elements.append(formatted_element)

    return "\n" + "\n".join(formatted_elements)

if __name__ == "__main__":
  data_file_path = "../Data/cleaned_test_df.parquet"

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