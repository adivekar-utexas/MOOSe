import os
import pytest
from typing import Dict, Any
from src.tasks_utils import Task
from src.prompt_template_utils import PromptTemplate
from src.data_input import Dataset
from src.llm_utils import LLM, PromptPrediction


# ---------- Setup Fixtures ---------- #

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
    Task(task_name="relevance", task_description="1–5, capturing all key points.", task_instruction="Focus on capturing all key points and essential information."),
    Task(task_name="consistency", task_description="1–5, accuracy and factual truth.", task_instruction="Evaluate the factual correctness of the summary."),
    Task(task_name="coherence", task_description="1–5, clarity and narrative flow.", task_instruction="Assess the logical flow and connectedness of sentences."),
    Task(task_name="fluency", task_description="1–5, grammar and readability.", task_instruction="Check grammar, clarity, and readability."),
  ]

  instructions = {
    "relevance": "Focus on capturing all key points and essential information.",
    "consistency": "Evaluate the factual correctness of the summary.",
    "coherence": "Assess the logical flow and connectedness of sentences.",
    "fluency": "Check grammar, clarity, and readability."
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
    temperature=0.3,
  )
  return llm


@pytest.fixture(scope="module")
def setup_dataset():
  file_path = "../expt/cleaned_test_df.parquet"
  dataset = Dataset.of(
    "parquet",
    file_path=file_path,
    dependent_variables=['machine_summary', 'text'],
    target_variables=['fluency', 'coherence'],
  )
  return dataset


# ---------- Actual Test Cases ---------- #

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
def test_prediction_generation(setup_prompt, setup_llm, setup_dataset, index):
  prompt = setup_prompt
  llm = setup_llm
  dataset = setup_dataset

  sample: Dict[str, Any] = dataset[index]
  prediction = PromptPrediction.of(prompt_template=prompt, input=sample, llm=llm)

  result_str = prediction.to_str()
  assert isinstance(result_str, str)
  assert len(result_str) > 0


# ---------- Run Tests via Main ---------- #

if __name__ == "__main__":
  print("\nRunning manual test execution...\n")

  # Test prompt creation
  prompt = setup_prompt()
  test_prompt_template_creation()
  print("Prompt template creation passed.")

  # Test LLM initialization
  llm = setup_llm()
  test_llm_initialization()
  print("LLM initialization passed.")

  # Run few prediction samples manually
  dataset = setup_dataset()
  for i in range(3):
    print(f"\n--- Prediction Test {i} ---")
    sample: Dict[str, Any] = dataset[i]
    prediction = PromptPrediction.of(prompt_template=prompt, input=sample,
                                     llm=llm)
    print(prediction.to_str())
    print("Prediction generation passed.\n")

  print("\nAll manual tests passed successfully!\n")