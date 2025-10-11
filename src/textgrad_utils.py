## Textual Gradient computer should contain a list of PromptPredictions as a parameter
import json
from morphic import Typed, MutableTyped
from typing import List, Dict, Tuple
from src.llm_utils import LLM, PromptPrediction
from src.tasks_utils import Task
from src.textual_loss_utils import TextualFeedback
from src.prompt_template_utils import PromptTemplate, UniObjectivePromptTemplate, MultiObjectivePromptTemplate
from src.prompt_trajectory import PromptTrajectory, TrajectoryElement


class TextGradsComputer(MutableTyped):
  ## This class is inherited from MutableTyped so as to cache tgc.grads
  llm : LLM
  prompt_template : PromptTemplate
  grads : Dict[str, str] | None = None

  def __get_stats(
      self, textual_feedbacks: List[TextualFeedback],
      predictions: List[PromptPrediction],
      reflection_prompt_templates: Dict[Task, PromptTemplate]
  ) -> Tuple[Dict[str, float], Dict[str, str]]:
    """A fn to fetch the scores and reflections of the textual feedbacks received."""
    feedback = textual_feedbacks[0]
    scores : Dict[str, float] = {}
    reflections : Dict[str, str] = {}

    for task in feedback.loss_fns.keys():
      loss_fn = feedback.loss_fns[task]

      scores[task.task_name] = loss_fn.compute_eval_metric(predictions)

      prompt_template = reflection_prompt_templates[task]
      reflections[task.task_name] = loss_fn.compute_reflection(prompt_template)[task.task_name]

    return scores, reflections


  def __get_tasks(self,  textual_feedbacks: List[TextualFeedback]) -> List[Task]:
    tasks: List[Task] = []
    sample_text_feedback = textual_feedbacks[0]
    sample_loss_fn = sample_text_feedback.loss_fns
    for task, _ in sample_loss_fn.items():
      tasks.append(task)

    return tasks

  def get_predictions(self, textual_feedbacks: List[TextualFeedback]) -> List[PromptPrediction]:
    predictions: List[PromptPrediction] = []
    for feedback in textual_feedbacks:
      predictions.append(feedback.prediction)
    return predictions

  def \
      compute_gradients(self, textual_feedbacks: List[TextualFeedback], reflection_prompt_templates : Dict[Task, PromptTemplate]) -> Dict[str, str]:
    if self.grads is not None:
      return self.grads

    reflection_lines : List[str] = []

    predictions : List[PromptPrediction] = self.get_predictions(textual_feedbacks)
    scores, reflections = self.__get_stats(textual_feedbacks, predictions, reflection_prompt_templates)

    for task_name, reflection_text in reflections.items():
      score_val = scores[task_name] if task_name in scores else None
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

    self.grads = gradients
    return gradients

class TextGradients(Typed):
  history : List[TrajectoryElement] = []
  top_k : PromptTrajectory

  def push_element(self, text_grad_computer: TextGradsComputer, textual_feedbacks: List[TextualFeedback]) -> None:
    prompt_template = text_grad_computer.prompt_template

    if isinstance(prompt_template, UniObjectivePromptTemplate):
      instruction : str = prompt_template.instruction

    elif isinstance(prompt_template, MultiObjectivePromptTemplate):
      instruction : Dict[str, str] = prompt_template.instruction

    else:
      raise TypeError(f"Unknown prompt template type: {type(prompt_template)}")

    predictions : List[PromptPrediction] = text_grad_computer.get_predictions(textual_feedbacks)
    scores : Dict[str, float] = textual_feedbacks[0].get_scores(predictions)

    element = TrajectoryElement(
      instructions=instruction,
      grads=text_grad_computer.grads,
      scores=scores,
      loss_fns=textual_feedbacks[0].loss_fns,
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
      scores_str = "\n".join(f"{k} : {v}" for k, v in ele.scores.items())

      formatted_element = (
        f"Ele {idx}:\n"
        f"## Instruction\n {instr_str}\n\n"
        f"## Grads\n {grads_str}\n\n"
        f"## Scores\n {scores_str}\n\n"
      )

      formatted_elements.append(formatted_element)

    return "\n" + "\n".join(formatted_elements)
