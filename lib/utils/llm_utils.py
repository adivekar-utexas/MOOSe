import os, litellm, time, json
import numpy as np
from dotenv import load_dotenv
from morphic import  Registry, AutoEnum
from abc import ABC, abstractmethod
from typing import Dict, Any
from lib.utils.prompt_template_utils import PromptTemplate
from lib.utils.tasks_utils import Task
from lib.utils.data_input import Dataset

load_dotenv()

class LLM(Registry, ABC):
  def __init__(self, model_name: str, api_key: str):
    self.model_name = model_name
    self.api_key = api_key

  @abstractmethod
  def call_llm(self, prompt: str):
    pass


class OpenRouterLLM(LLM):
  aliases = ["openrouter", "OPEN-R"]

  def __init__(self, model_name: str, api_key: str,  temperature: float = 0.3, top_p: float = 0.95, retries: int = 10, backoff: float = 1.0, jitter: float = 0.25):
    super().__init__(model_name, api_key)
    self.temperature = temperature
    self.top_p = top_p
    self.retries = retries
    self.backoff = backoff
    self.jitter = jitter

  def call_llm(self, prompt: str):
    if not self.api_key:
      raise ValueError("OPENROUTER_API_KEY environment variable not set.")

    model = "openrouter/" + self.model_name
    litellm.api_key = self.api_key

    messages = [{"role" : "user", "content" : prompt}]

    for attempt in range(self.retries):
      print(f"Attempting to call OpenRouter API.. (Attempt {attempt + 1}/{self.retries})")
      try:
        response = litellm.completion(
          model=model,
          messages=messages,
          api_key=litellm.api_key,
          temperature=self.temperature,
          top_p=self.top_p,
        )

        print("API call successful.")
        return response["choices"][0]["message"]["content"]
      except Exception as e:
        print(f"API call failed: {e}.")

        if attempt + 1 == self.retries:
          print("All retries failed.")
          raise Exception(f"API request failed with {self.retries} retries.") from e

        backoff_time = self.backoff * (2 ** attempt)
        jitter = np.random.uniform(0, backoff_time * self.jitter)
        sleep_duration = backoff_time + jitter
        print(f"Retrying API call in {sleep_duration:.2f} seconds...")
        time.sleep(sleep_duration)

    return ""

class PromptPrediction(Registry, ABC):
  def __init__(self, prompt_template: PromptTemplate, input: Dataset, llm: LLM, idx: int):
    self.llm : LLM = llm
    self.prompt_template : PromptTemplate = prompt_template

    raw_sample = input[idx]
    self.input : Dict[str, str] = {
      "dependent_variables": raw_sample["dependent_variables"],
      "target_variables": raw_sample["target_variables"],
    }
    ## prompt is the string format of PromptTemplate instance
    self.prompt : str = self.prompt_template.to_str() + "\n\n"

    dependent_vars = self.input.get("dependent_variables", {})
    self.prompt += "## Sample Point\n"
    self.prompt += "".join([f"{k} : {v}\n" for k, v in dependent_vars.items()])
    self.prompt = self.prompt.strip()

    ## get the output
    self.output : str = self.llm.call_llm(self.prompt)

  def to_dict(self) -> Dict[str, Any]:
    return {
      "input": self.input,
      "output": json.loads(self.output),
      "prompt": self.prompt,
      "llm": self.llm,
    }

  def to_str(self) -> str:
    return (
      f"Input: {self.input}\n"
      f"Output: {self.output}\n"
      f"Prompt: {self.prompt}\n"
      # f"LLM: {self.llm}\n"
    )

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
    Task("relevance", "1–5, capturing all key points."),
    Task("consistency", "1–5, accuracy and factual truth."),
    Task("coherence", "1–5, clarity and narrative flow."),
    Task("fluency", "1–5, grammar and readability.")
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
    api_key=api_key
  )

  file_path = "../Data/cleaned_test_df.parquet"
  dataset = Dataset.of(
    "parquet",
    file_path=file_path,
    dependent_variables=['machine_summary', 'text'],
    target_variables=['fluency', 'coherence'],
  )

  for i in range(5):
    prediction = PromptPrediction(prompt, dataset, llm, idx=i)
    print(prediction.to_str())
    print("\n\n")