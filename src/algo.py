import os, json
from tqdm import tqdm
from morphic import Registry, Typed
from abc import ABC, abstractmethod
from pydantic import conint, confloat, constr
from typing import List, Dict, Any, Optional
from src.data_input import Dataset
from src.tasks_utils import Task
from src.prompt_template_utils import PromptTemplate, UniObjectivePromptTemplate
from src.llm_utils import LLM, PromptPrediction
from src.loss_fn_utils import LossFunction
from src.textual_loss_utils import TextualFeedback
from src.textgrad_utils import TextGradsComputer, TextGradients
from src.prompt_trajectory import PromptTrajectory
from src.prompt_optimizer_utils import PromptOptimizer
from src.asyncio_executor import RestrictedConcurrencyThreadPoolExecutor

class PromptAlgorithm(Typed, Registry, ABC):
  ## df : Dataset
  tasks : List[Task]
  epochs : conint(gt=0)  ## Epochs should be greater than 0
  epochs_per_eval : conint(gt=0) = 1

  @abstractmethod
  def train(self, df: Dataset, initial_prompt: PromptTemplate) -> Dict[str, Any]:
    ## Call evaluate after every few epochs
    pass

  @abstractmethod
  def evaluate(self, df: Dataset, final_prompt: PromptTemplate) -> Dict[str, Dict[str, float]]:
    pass

  @abstractmethod
  def dump_results(self) -> None:
    pass

class OPRO(PromptAlgorithm):
  aliases = ["opro", "OPRO"]
  task_llm: LLM
  optim_llm: LLM
  k: conint(ge=1)

  ## Take task_prompt directly
  def train(self, df : Dataset, initial_prompt: PromptTemplate) -> Dict[str, Any]:
    results = {}

    top_k = PromptTrajectory(k=self.k)
    text_gradients : TextGradients = TextGradients(
      top_k=top_k, history=[]
    )

    instructions = {task.task_name : task.task_instruction for task in self.tasks}

    for _ in range(self.epochs):
      task_prompt = PromptTemplate.of(
        "multi",
        skeleton=self.eval_skeleton,
        tasks=tasks,
        instruction=instructions,
      )

    ## Getting predictions for each class
    executor = RestrictedConcurrencyThreadPoolExecutor(max_workers=self.max_workers, max_calls_per_second=self.calls_per_minute/60)
    futures = [
      executor.submit(PromptPrediction, llm=self.task_llm, input=input, prompt_template=task_prompt)
      for input in self.df.get_data()
    ]
    prompt_predictions : List[PromptPrediction] = [
      fut.result() for fut in tqdm(futures, desc="Generating Predictions")
    ]


    ## Getting loss_fns for each task, also currently using optim_llm for reflections
    loss_fns : Dict[Task, LossFunction] = {}
    for task in self.tasks:
      reflection_skeleton: str = """
You are given a dictionary with their accuracy scores between 0 to 1 which were prompted on their said instruction that are mentioned below, your task is to reflect upon their performance on each metric.
Your reflection should be accurate to show whether the instruction underperformed for the said instruction or not. 
Just include your reflection in 2-3 sentences and do not include anything else.
"""

      reflection_prompt_template = PromptTemplate.of(
        "single",
        skeleton=reflection_skeleton,
        instruction=task.task_instruction, task=str(task)
      )

      loss_fn : LossFunction = LossFunction(
        type=task.task_type, llm=self.optim_llm, predictions=prompt_predictions,
        reflection_prompt_template=reflection_prompt_template, task=task
      )

      loss_fns[task] = loss_fn

    textual_feedbacks : List[TextualFeedback] = []
    for pred in prompt_predictions:
      feedback = TextualFeedback(
        prompt_template=task_prompt, prediction=pred, loss_fns=loss_fns,
      )
      textual_feedbacks.append(feedback)

    ## Gradients
    gradient_skeleton: str = f"""
You are given task-level reflections and scores for a prompt's performance across multiple tasks.
Your job is to recommend **how to improve the instructions** for each task, given the issues reflected.
Task names: {', '.join([t.task_name for t in self.tasks])}

Return ONLY a valid JSON object in this format:
{{
  "task_name_1": "Recommendation for improvement 1",
  "task_name_2": "Recommendation for improvement 2",
  ...
}}

DO NOT add explanations or prose outside the JSON.
        """

    gradient_prompt_template = PromptTemplate.of(
      "multi",
      skeleton=gradient_skeleton,
      instruction=instructions,
      tasks=self.tasks,
    )

    tg_computer : TextGradsComputer = TextGradsComputer(prompt_template=gradient_prompt_template, llm=self.optim_llm)

    gradients : Dict[str, str] = tg_computer.compute_gradients(textual_feedbacks=textual_feedbacks)
    text_gradients.push_element(tg_computer, textual_feedbacks)

    meta_prompt_instruction: str = f'''
Generate improved instructions in JSON format, based on the previous performances given below:

{text_gradients.get_top_k_str()}.

Use the exact task names from the list: {', '.join([t.task_name for t in self.tasks])}
{{
  "instructions" : {{
    "task1" : "improved instruction",
    "task2" : "improved instruction",
    ...
  }}
}}
'''
    meta_prompt_template : UniObjectivePromptTemplate = UniObjectivePromptTemplate(
      skeleton="You are a meta-optimizer. Given top-k previous instructions, generate improved ones. Only adhere to the output format given to you and do not contain anything else.",
      instruction=meta_prompt_instruction,
      task="meta-optimization"
    )

    optimizer = PromptOptimizer(
      meta_prompt_template=meta_prompt_template, llm=self.optim_llm,
      skeleton=self.eval_skeleton,
    )

    updated_prompt: PromptTemplate = optimizer.optimize(text_grads=text_gradients)

    ## Updating the tasks
    updated_tasks : Dict[str, Task] = {t.task_name : t for t in self.tasks}
    for task in self.tasks:
      if task.task_name in updated_tasks:
        updated_task = updated_tasks[task.task_name]
        task.task_instruction = updated_task.task_instruction

    results : Dict[str, Any] = {
      "top-k" : text_gradients.get_top_k_str(),
      "history" : text_gradients.history,
    }

    return results

  def dump_results(self) -> None:
    file_path = f"{self.optim_llm.model_name}_opro_results.txt"
    return