import os
import json
import pytest
from typing import List, Dict, Any
from expt.dataset import SummEval
from prompt_moo.llm_utils import LLM, PromptPrediction
from prompt_moo.prompt_template_utils import PromptTemplate
from prompt_moo.tasks_utils import Task
from prompt_moo.data_input import Dataset


@pytest.mark.integration
def test_summar_eval_llm_batch(openrouter_api_key):
    # Load dataset
    df_cls = Dataset.get_subclass("SummEval")
    train_df = df_cls.train("../expt/")

    prompt_predictions: List[PromptPrediction] = []
    for _, row in train_df.head(20).iterrows():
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

    # Assertions: basic sanity checks
    assert isinstance(results, list)
    assert len(results) == 20

    for res in results:
        assert "input" in res
        assert "output" in res
        assert isinstance(res["output"], dict)
        assert "scores" in res["output"]

    # Optionally print outputs for debugging
    for i, res in enumerate(results, 1):
        print(f"\n=== Sample {i} ===")
        print(json.dumps(res, indent=2))
