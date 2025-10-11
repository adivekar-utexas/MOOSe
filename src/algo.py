from morphic import Registry, Typed
from abc import ABC, abstractmethod
from pydantic import conint
from typing import List, Dict, Any
from src.data_input import Dataset
from src.tasks_utils import Task
from src.prompt_template_utils import PromptTemplate, UniObjectivePromptTemplate
from src.llm_utils import LLM, PromptPrediction
from src.loss_fn_utils import LossFunction
from src.textual_loss_utils import TextualFeedback
from src.textgrad_utils import TextGradsComputer, TextGradients
from src.prompt_trajectory import PromptTrajectory
from src.prompt_optimizer_utils import PromptOptimizer

class PromptAlgorithm(Typed, Registry, ABC):
  ## df : Dataset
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
  task_losses : Dict[str, str]

  ## Take task_prompt directly
  def train(self, df : Dataset, initial_prompt: PromptTemplate) -> Dict[str, Any]:
    results = {}

    top_k = PromptTrajectory(k=self.k)
    text_gradients : TextGradients = TextGradients(
      top_k=top_k, history=[]
    )

    tasks : List[Task] = initial_prompt.tasks

    for epoch in range(self.epochs):
      print(f"\n===== Epoch {epoch + 1}/{self.epochs} =====")
      instructions = {task.task_name: task.task_instruction for task in tasks}

      if epoch == 0:
        eval_prompt_template = initial_prompt
      else:
        eval_prompt_template = PromptTemplate.of(
          "multi",
          skeleton=initial_prompt.skeleton,
          instruction=instructions,
          tasks=tasks
        )

      # -------- Predictions ----------
      predictions : List[PromptPrediction] = []
      for input in df.head(10):
        pred=PromptPrediction(input=input)
        predictions.append(pred)

      self.task_llm.call_llm_batch(eval_prompt_template, predictions)

      # -------- Loss Fns + Reflections ----------- #
      loss_fns : Dict[Task, LossFunction] = {}
      reflection_prompt_templates : Dict[Task, PromptTemplate] = {}
      for task in tasks:
        reflection_skeleton = """
You are given the evaluation results for a specific metric (Accuracy, Log Cross-Entropy Loss, or F1 Score) for a task. 
Your job is to reflect on the model's performance for this metric and the associated instruction.

- If the metric is **Accuracy** or **F1 Score**, higher values indicate better performance. 
- If the metric is **Log Cross-Entropy Loss (LCE)**, lower values indicate better performance.

Write 2–3 sentences reflecting on how well the instruction performed for this metric.
Focus only on the metric's value and its implication for performance — do not explain what the metric is or add any extra commentary.
Do not include JSON, bullet points, or any other formatting beyond plain sentences.
        """

        reflection_prompt_template = PromptTemplate.of(
          "single",
          skeleton=reflection_skeleton,
          instruction=task.task_instruction,
          task=str(task)
        )

        metric_name = self.task_losses[task.task_name]
        loss_type = "max" if metric_name.lower() in ['accuracy', 'f1'] else "min"

        loss_fn = LossFunction.of(
          registry_key=self.task_losses[task.task_name],
          type=loss_type,
          llm=self.optim_llm,
          predictions=predictions,
          reflection_prompt_template=reflection_prompt_template,
          task=task
        )

        loss_fns[task] = loss_fn
        reflection_prompt_templates[task] = reflection_prompt_template

      textual_feedbacks: List[TextualFeedback] = [
        TextualFeedback(
          task_prompt_template=eval_prompt_template,
          prediction=pred,
          loss_fns=loss_fns,
        ) for pred in predictions
      ]

      gradient_skeleton = f"""
You are given task-level reflections and scores for a prompt's performance across multiple tasks.
Your job is to recommend **how to improve the instructions** for each task, given the issues reflected.
Task names: {', '.join([t.task_name for t in tasks])}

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
        tasks=tasks
      )

      tg_computer = TextGradsComputer(
        prompt_template=gradient_prompt_template,
        llm=self.optim_llm,
      )

      gradients = tg_computer.compute_gradients(textual_feedbacks=textual_feedbacks, reflection_prompt_templates=reflection_prompt_templates)
      text_gradients.push_element(tg_computer, textual_feedbacks)

      meta_prompt_instruction = f'''
Generate improved instructions in JSON format, based on the previous performances given below:

{text_gradients.get_top_k_str()}.

Use the exact task names from the list: {', '.join([t.task_name for t in tasks])}
{{
  "instructions" : {{
    "task1" : "improved instruction",
    "task2" : "improved instruction",
    ...
  }}
}}
      '''
      meta_prompt_template = UniObjectivePromptTemplate(
        skeleton="You are a meta-optimizer. Given top-k previous instructions, generate improved ones. Only adhere to the output format given to you and do not contain anything else.",
        instruction=meta_prompt_instruction,
        task="meta-optimization"
      )

      optimizer = PromptOptimizer(
        meta_prompt_template=meta_prompt_template,
        llm=self.optim_llm,
        skeleton=eval_prompt_template.skeleton,
      )

      updated_prompt : PromptTemplate = optimizer.optimize(text_gradients)

      # ------- Update Task Instructions for next epoch ------
      updated_instr_map = updated_prompt.instruction
      for t in tasks:
        if t.task_name in updated_instr_map:
          t.task_instruction = updated_instr_map[t.task_name]

    top_k_list = text_gradients.get_top_k_list()
    best_candidate = top_k_list[0]

    results = {
      "top-k" : text_gradients.get_top_k_str(),
      "history" : text_gradients.history,
      "best-prompt" : PromptTemplate.of(
        "multiple",
        skeleton=initial_prompt.skeleton,
        instruction=best_candidate.instructions,
        tasks=[task for task in best_candidate.loss_fns.keys()]
      ),
    }
    return results

  def dump_results(self) -> None:
    file_path = f"{self.optim_llm.model_name}_opro_results.txt"
    return

  def evaluate(self, df: Dataset, final_prompt : PromptTemplate) -> Dict[str, Dict[str, float]]:
    return {}