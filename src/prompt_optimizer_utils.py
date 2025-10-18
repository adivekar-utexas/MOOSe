import json
from morphic import Typed
from typing import List, Dict
from src.llm_utils import LLM
from src.prompt_trajectory import TrajectoryElement
from src.tasks_utils import Task
from src.prompt_template_utils import UniObjectivePromptTemplate, \
  PromptTemplate, MultiObjectivePromptTemplate
from src.textgrad_utils import TextGradients


class PromptOptimizer(Typed):
  meta_prompt_template : UniObjectivePromptTemplate
  llm : LLM
  skeleton : str


  def optimize(self, text_grads: TextGradients, tasks : List[Task]) -> PromptTemplate:

    meta_prompt = (
      self.meta_prompt_template.to_str()
      + f"\nTasks: {"\n".join(f"{task.task_name} : {task.task_description}" for task in tasks)}\n"
      + text_grads.get_top_k_str()
    )
    resp = self.llm.call_llm(meta_prompt)

    start = resp.find('{')
    end = resp.rfind('}') + 1

    if start == -1 and end == 0:
      raise ValueError(f"LLM response does not contain JSON: {resp}")

    json_str = resp[start:end]
    # print(json_str)
    json_response = json.loads(json_str)

    ## Uni
    # - For uni-objective: {"instruction": "..."}
    # - For multi-objective: {"instructions": {"task_name": "...", ...}}
    if "instruction" in json_response and isinstance(json_response["instruction"], str):
      return UniObjectivePromptTemplate(
        skeleton=self.skeleton,
        task = str(tasks[0]),
        instruction = json_response["instruction"],
      )

    elif "instructions" in json_response and isinstance(json_response["instructions"], dict):
      instr_dict : Dict[str, str] = json_response["instructions"]

      ## Updating the task instruction field of each Task Object
      for task in tasks:
        if task.task_name in instr_dict:
          task.task_instruction = instr_dict[task.task_name]

      if len(instr_dict) != len(tasks):
        task_names = {t.task_name for t in tasks}
        extra = set(instr_dict.keys()) - task_names
        if extra:
          raise ValueError(f"Instruction keys {extra} do not match tasks {task_names}")

      return MultiObjectivePromptTemplate(
        skeleton=self.skeleton,
        tasks=tasks,
        instruction=instr_dict
      )

    else:
      raise ValueError(f"JSON response format not recognized: {json_response}")
