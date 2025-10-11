import pytest, os
from src.data_input import Dataset
from src.tasks_utils import Task
from src.llm_utils import LLM
from dotenv import load_dotenv
from src.algo import PromptAlgorithm
from typing import List, Dict, Optional

@pytest.mark.integration
def test_opro():
  data_file_path = "../expt/cleaned_train_df.parquet"

  df = Dataset.of(
    "par",
    file_path=data_file_path,
    target_variables=["fluency", "coherence", "consistency", "relevance"],
    dependent_variables=["machine_summary", "text"]
  )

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

  task_flu = Task(task_name="fluency",
                  task_description="1–5, grammar and readability.",
                  task_instruction="Check grammar, clarity, and readability.", task_type='max')
  task_coh = Task(task_name="coherence",
                  task_description="1–5, clarity and narrative flow.",
                  task_instruction="Assess the logical flow and connectedness of sentences.", task_type='max')
  task_rel = Task(task_name="relevance",
                  task_description="1–5, capturing all key points.",
                  task_instruction="Focus on capturing all key points and essential information.", task_type='max')
  task_cons = Task(task_name="consistency",
                   task_description="1–5, accuracy and factual truth.",
                   task_instruction="Evaluate the factual correctness of the summary.", task_type='max')

  tasks = [task_flu, task_coh, task_rel, task_cons]

  api_key = os.getenv("OPENROUTER_API_KEY")
  rater_llm = LLM.of(
    "openrouter",
    model_name="meta-llama/llama-3.1-8b-instruct",
    api_key=api_key, temperature=0.2
  )

  optim_llm = LLM.of(
    "openrouter",
    model_name="meta-llama/llama-3.1-8b-instruct",
    api_key=api_key, temperature=0.2
  )

  opro = PromptAlgorithm.of(
    "OPRO", df=df, rat_llm=rater_llm, optim_llm=optim_llm,
    eval_skeleton=evaluation_skeleton, epochs=5, tasks=tasks, k=3
  )

  res = opro.run()
  # print(res["top-k"])
  print(res["history"])


if __name__ == '__main__':
  test_opro()
