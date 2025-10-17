import os
import pytest
from typing import Dict, Any, List
from src.tasks_utils import Task
from src.prompt_template_utils import PromptTemplate
from src.data_input import Dataset
from src.llm_utils import LLM, PromptPrediction


# ---------- Fixtures ---------- #

@pytest.fixture(scope="module")
def setup_prompt():
  evaluation_skeleton = """
Evaluation Prompt for LLM Summary Quality

Evaluates a summary based on multiple criteria with 1–5 scoring.
Your output must be strictly a JSON format like this ->

{{
  "scores": {{
    "task1" : 1|2|3|4|5,
    "task2" : 1|2|3|4|5,
    ...
  }}
}}

Do NOT include any other component other than the JSON format, no explanation.
  """

  tasks = [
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
    Task(
      task_name="coherence",
      task_description="1–5, clarity and narrative flow.",
      task_instruction="Assess the logical flow and connectedness of sentences.",
    ),
    Task(
      task_name="fluency",
      task_description="1–5, grammar and readability.",
      task_instruction="Check grammar, clarity, and readability.",
    ),
  ]

  instructions = {
    task.task_name: task.task_instruction for task in tasks
  }

  prompt = PromptTemplate.of(
    "multi",
    skeleton=evaluation_skeleton,
    instruction=instructions,
    tasks=tasks,
  )
  return prompt


@pytest.fixture(scope="module")
def setup_llm():
  api_key = os.getenv("OPENROUTER_API_KEY")
  llm = LLM.of(
    "openrouter",
    model_name="meta-llama/llama-3.1-8b-instruct",
    api_key=api_key,
    temperature=0.3
  )
  return llm


@pytest.fixture(scope="module")
def setup_dataset():
  file_path = "../expt/summeval/cleaned_test_df.parquet"
  dataset = Dataset.of(
    "parquet",
    file_path=file_path,
    dependent_variables=["machine_summary", "text"],
    target_variables=["fluency", "coherence", "consistency", "relevance"],
  )
  return dataset


# ---------- Tests ---------- #

def test_prompt_template_creation(setup_prompt):
  prompt = setup_prompt
  assert prompt is not None
  assert hasattr(prompt, "skeleton")
  assert "Evaluation Prompt" in prompt.skeleton


def test_llm_initialization(setup_llm):
  llm = setup_llm
  assert llm is not None
  assert hasattr(llm, "model_name")
  assert "llama" in llm.model_name


@pytest.mark.parametrize("index", range(3))
def test_prompt_prediction_single(setup_prompt, setup_llm, setup_dataset, index):
  prompt = setup_prompt
  llm = setup_llm
  dataset = setup_dataset

  sample: Dict[str, Any] = dataset.get_data()[index]
  prediction = PromptPrediction(input=sample)

  output = prediction._get_output(prompt, llm)
  assert isinstance(output, dict)
  prediction.output = output

  result_str = prediction.to_str(prompt)
  assert isinstance(result_str, str)
  assert "Input" in result_str
  assert "Output" in result_str


def test_prompt_prediction_batch(setup_prompt, setup_llm, setup_dataset):
  prompt = setup_prompt
  llm = setup_llm
  dataset = setup_dataset

  samples: List[PromptPrediction] = [
    PromptPrediction(input=dataset[i]) for i in range(3)
  ]

  results = llm.call_llm_batch(prompt, samples)
  assert isinstance(results, list)
  assert len(results) == 3

  for res in results:
    assert "input" in res
    assert "output" in res