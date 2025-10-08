## Textual Gradient computer should contain a list of PromptPredictions as a parameter
import json
from morphic import Registry, Typed
from typing import List, Dict, Union
from src.llm_utils import LLM, PromptPrediction
from src.tasks_utils import Task
from src.textual_loss_utils import TextualFeedback
from src.prompt_template_utils import PromptTemplate, UniObjectivePromptTemplate, MultiObjectivePromptTemplate
from src.prompt_trajectory import PromptTrajectory, TrajectoryElement


class TextGradsComputer(Typed):
  aliases = ["grad-c", "tg-c"]

  def __init__(self, prompt_template: PromptTemplate, llm: LLM):
    self.prompt_template : PromptTemplate = prompt_template
    # self.textual_feedbacks  : List[TextualFeedback] = textual_feedbacks
    self.llm : LLM = llm
    # self.predictions : List[PromptPrediction] = self._get_predictions()
    # self.tasks : List[Task] = self._get_tasks()
    # self.reflections : Dict[str, str] = self.textual_feedbacks[0].reflections
    # self.scores : Dict[str, float] = self.textual_feedbacks[0].scores
    # self.grads : Dict[str, str] = self.compute_gradients()

  def _get_tasks(self,  textual_feedbacks: List[TextualFeedback]) -> List[Task]:
    tasks: List[Task] = []
    sample_text_feedback = textual_feedbacks[0]
    sample_loss_fn = sample_text_feedback.loss_fns
    for task, _ in sample_loss_fn.items():
      tasks.append(task)

    return tasks

  def _get_predictions(self,  textual_feedbacks: List[TextualFeedback]) -> List[PromptPrediction]:
    predictions: List[PromptPrediction] = []
    for feedback in textual_feedbacks:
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

class TextGradients(Typed):
  aliases = ["grad", "tg"]
  def __init__(self, textual_feedbacks: List[TextualFeedback], history: List[Dict[Task, str]], k: Union[int, None]): # top_k_prev_prompts: TopKHeap):
    self.history : List[Dict[Task, str]] = history                      ## History of all the instructions across epochs
    self.k : Union[int, None] = k if k is not None else 10
    self.top_k : PromptTrajectory = PromptTrajectory(k)

  def push_element(self, text_grad_computer: TextGradsComputer) -> None:
    prompt_template = text_grad_computer.prompt_template

    if isinstance(prompt_template, UniObjectivePromptTemplate):
      instruction : str = prompt_template.instruction

    elif isinstance(prompt_template, MultiObjectivePromptTemplate):
      instruction : Dict[str, str] = prompt_template.instruction

    else:
      raise TypeError(f"Unknown prompt template type: {type(prompt_template)}")

    element = TrajectoryElement(
      instructions=instruction,
      grads=text_grad_computer.grads,
      scores=text_grad_computer.scores,
      loss_fns=text_grad_computer.textual_feedbacks[0].loss_fns,
    )

    self.top_k.push(element)
    return

  def get_top_k_list(self) -> List[TrajectoryElement]:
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
