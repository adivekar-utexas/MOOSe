import os
import pytest
from dotenv import load_dotenv
from typing import List, Dict, Any
from prompt_moo.llm_utils import LLM, PromptPrediction
from prompt_moo.data_input import Dataset
from expt.dataset import SummEval
from prompt_moo.tasks_utils import Task
from prompt_moo.prompt_template_utils import PromptTemplate
from prompt_moo.loss_fn_utils import LossFunction, AccuracyLoss, LCELoss, F1Loss


@pytest.mark.integration
def test_end_to_end_loss_fn_pipeline(openrouter_api_key):
    df_cls = Dataset.get_subclass("SummEval")
    train_df = df_cls.train("../expt/")

    prompt_predictions: List[PromptPrediction] = []

    for _, row in train_df.head(10).iterrows():
        input_dict: Dict[str, Dict[str, Any]] = {
            "input_cols": {col: row[col] for col in df_cls.input_cols if col in row},
            "gt_cols": {col: row[col] for col in df_cls.gt_cols if col in row},
        }
        prompt_predictions.append(PromptPrediction(input=input_dict))

    # Define evaluation skeleton and tasks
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

    tasks: List[Task] = [
        Task(
            task_name="fluency",
            task_description="1–5, grammar and readability.",
            task_instruction="Check grammar, clarity, and readability.",
        ),
        Task(
            task_name="coherence",
            task_description="1–5, clarity and narrative flow.",
            task_instruction="Assess the logical flow and connectedness of sentences.",
        ),
        Task(
            task_name="relevance",
            task_description="1–5, capturing all key points.",
            task_instruction="Focus on capturing all key points and essential information.",
        ),
        Task(
            task_name="consistency",
            task_description="1–5, accuracy and factual truth.",
            task_instruction="Evaluate the factual correctness of the summary.",
        ),
    ]

    instructions: Dict[str, str] = {
        task.task_name: task.task_description for task in tasks
    }

    task_prompt_template = PromptTemplate.of(
        "multi", skeleton=evaluation_skeleton, instruction=instructions, tasks=tasks
    )

    # Initialize LLM
    if openrouter_api_key is None:
        pytest.skip("OPENROUTER_API_KEY not found in _env file")
    
    llm = LLM.of(
        "openrouter",
        model_name="meta-llama/llama-3.1-8b-instruct",
        api_key=openrouter_api_key,
        temperature=0.3,
    )

    # Call LLM batch
    results: List[Dict[str, Any]] = llm.call_llm_batch(
        prompt_template=task_prompt_template,
        prompt_predictions=prompt_predictions,
        df=df_cls,
    )

    reflection_skeleton = """
You are given a dictionary with their accuracy scores between 0 to 1 which were prompted on their said instruction that are mentioned below, your task is to reflect upon their performance on each metric.
Your reflection should be accurate to show whether the instruction underperformed for the said instruction or not. 
Just include your reflection in 2-3 sentences and do not include anything else.
  """
    reflection_prompt_template_flu = PromptTemplate.of(
        "single",
        skeleton=reflection_skeleton,
        instruction=instructions["fluency"],
        task=str(tasks[0]),
    )

    reflection_prompt_template_rel = PromptTemplate.of(
        "single",
        skeleton=reflection_skeleton,
        instruction=instructions["relevance"],
        task=str(tasks[2]),
    )

    reflection_prompt_template_cons = PromptTemplate.of(
        "single",
        skeleton=reflection_skeleton,
        instruction=instructions["consistency"],
        task=str(tasks[3]),
    )

    # Define LossFunctions for selected tasks
    fluency_loss = LossFunction.of(
        "accuracy",
        llm=llm,
        type="max",
        task=tasks[0],
        reflection_prompt_template=reflection_prompt_template_flu,
    )
    consistency_loss = LossFunction.of(
        "lce",
        llm=llm,
        type="min",
        task=tasks[3],
        reflection_prompt_template=reflection_prompt_template_cons,
    )
    relevance_loss = LossFunction.of(
        "f1",
        llm=llm,
        type="max",
        task=tasks[2],
        reflection_prompt_template=reflection_prompt_template_rel,
    )

    # Compute metrics
    fluency_score = fluency_loss.compute_eval_metric(results)
    consistency_score = consistency_loss.compute_eval_metric(results)
    relevance_score = relevance_loss.compute_eval_metric(results)

    # Simple assertions to ensure metrics are within expected range
    assert 0.0 <= fluency_score <= 1.0, (
        f"Fluency accuracy out of range: {fluency_score}"
    )
    assert consistency_score >= 0.0, (
        f"Consistency LCE loss negative: {consistency_score}"
    )
    assert 0.0 <= relevance_score <= 1.0, (
        f"Relevance F1 out of range: {relevance_score}"
    )

    # Optionally print results for inspection
    print("\n=== Loss Function Scores ===")
    print(f"Fluency Accuracy: {fluency_score}")
    print(f"Consistency LCE Loss: {consistency_score}")
    print(f"Relevance F1 Score: {relevance_score}")
