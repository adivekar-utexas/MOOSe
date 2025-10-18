import json
from morphic import Typed
from typing import List, Dict, Optional
from src.llm_utils import LLM, PromptPrediction
from src.loss_fn_utils import LossFunction
from src.tasks_utils import Task
from src.textual_loss_utils import TextualFeedback
from src.prompt_template_utils import PromptTemplate, UniObjectivePromptTemplate, MultiObjectivePromptTemplate
from src.prompt_trajectory import PromptTrajectory, TrajectoryElement


class TextGradsComputer(Typed):
  llm : LLM
  prompt_template : PromptTemplate


  def compute_gradients(
      self,
      ## prediction_results: List[Dict[str, Dict[str, Any]]],
      scores: Dict[str, Dict[str, float]],
      reflections: Optional[List[Dict[str, str]]] = None
  ) -> Dict[str, str]:
    """
    Compute textual gradients given predicted results, scores, and reflections.
    The `scores` and `reflections` are passed in directly instead of being computed here.
    """
    reflection_lines : List[str] = []

    if reflections is not None:
      # Merge all reflection dicts into a single block
      for reflection_dict in reflections:
        for task_name, reflection_text in reflection_dict.items():
          score_dict = scores.get(task_name, {})
          for loss_name, score_val in score_dict.items():
            score_str = f"{loss_name}: {score_val:.4f}"
            reflection_lines.append(
              f"{task_name} : {reflection_text}, {score_str}"
            )
    else:
      # Use only scores if no reflections are available
      for task_name, score_dict in scores.items():
        for loss_name, score_val in score_dict.items():
          score_str = f"{loss_name}: {score_val:.4f}"
          reflection_lines.append(f"{task_name} : {score_str}")

    reflection_block = "\n".join(reflection_lines)
    # print(reflection_block)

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
  history : List[TrajectoryElement] = []
  top_k : PromptTrajectory

  def push_element(
      self, text_grad_computer: TextGradsComputer,
      scores: Dict[str, Dict[str, float]],
      loss_fns: Dict[Task, LossFunction],
      reflections: Optional[List[Dict[str, str]]] = None,
  ) -> None:
    '''
    Push a new element into the history and top_k based on gradients computed by the
    TextGradsComputer.
    '''
    prompt_template = text_grad_computer.prompt_template

    if isinstance(prompt_template, UniObjectivePromptTemplate):
      instruction : str = prompt_template.instruction

    elif isinstance(prompt_template, MultiObjectivePromptTemplate):
      instruction : Dict[str, str] = prompt_template.instruction

    else:
      raise TypeError(f"Unknown prompt template type: {type(prompt_template)}")

    grads = text_grad_computer.compute_gradients(scores, reflections)

    element = TrajectoryElement(
      instructions=instruction,
      grads=grads,
      scores=scores,
      loss_fns=loss_fns,
    )

    self.top_k.push(element)
    self.history.append(element)
    return

  def get_history(self) -> List[TrajectoryElement]:
    return self.history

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

      # Format scores dict: {task: {loss_name: value}}
      scores_lines = []
      for task_name, loss_dict in ele.scores.items():
        for loss_name, score_val in loss_dict.items():
          scores_lines.append(f"{task_name} - {loss_name}: {score_val:.4f}")
      scores_str = "\n".join(scores_lines)

      formatted_element = (
        f"Ele {idx}:\n"
        f"## Instruction\n {instr_str}\n\n"
        f"## Grads\n {grads_str}\n\n"
        f"## Scores\n {scores_str}\n\n"
      )

      formatted_elements.append(formatted_element)

    return "\n" + "\n".join(formatted_elements)
