import os
from typing import Dict, Any
from src.tasks_utils import Task
from src.prompt_template_utils import PromptTemplate
from src.data_input import Dataset
from src.llm_utils import LLM, PromptPrediction


if __name__ == "__main__":

  # openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
  # repsonse = check_valid_key(model="openrouter/openai/gpt-3.5-turbo", api_key=openrouter_api_key)
  # print(repsonse)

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
    Task(task_name="relevance", task_description="1–5, capturing all key points."),
    Task(task_name="consistency", task_description="1–5, accuracy and factual truth."),
    Task(task_name="coherence", task_description="1–5, clarity and narrative flow."),
    Task(task_name="fluency", task_description="1–5, grammar and readability.")
  ]

  instructions = {
    "Relevance": "Focus on capturing all key points and essential information.",
    "Consistency": "Evaluate the factual correctness of the summary.",
    "Coherence": "Assess the logical flow and connectedness of sentences.",
    "Fluency": "Check grammar, clarity, and readability."
  }

  prompt = PromptTemplate.of(
    "multi",
    skeleton=evaluation_skeleton,
    instruction=instructions,
    tasks=tasks,
  )

  api_key = os.getenv("OPENROUTER_API_KEY")
  llm = LLM.of(
    "openrouter",
    model_name="meta-llama/llama-3.1-8b-instruct",
    api_key=api_key,
    temperature=0.3,
    top_p=1.0,
    retries=10,
    backoff=2,
    jitter=1
  )

  file_path = "../expt/cleaned_test_df.parquet"
  dataset = Dataset.of(
    "parquet",
    file_path=file_path,
    dependent_variables=['machine_summary', 'text'],
    target_variables=['fluency', 'coherence'],
  )

  for i in range(5):
    input : Dict[str, Any] = dataset[i]
    prediction = PromptPrediction.of(prompt_template=prompt, input=input, llm=llm)
    print(prediction.to_str(i))
    print("\n\n")