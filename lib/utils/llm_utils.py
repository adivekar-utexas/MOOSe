import os, litellm, time
import numpy as np
from dotenv import load_dotenv
from litellm import check_valid_key
from morphic import  Registry, AutoEnum
from abc import ABC, abstractmethod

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
    if not api_key:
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


if __name__ == "__main__":

  # openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
  # repsonse = check_valid_key(model="openrouter/openai/gpt-3.5-turbo", api_key=openrouter_api_key)
  # print(repsonse)
  prompt = "What is the point of life?"
  api_key = os.getenv("OPENROUTER_API_KEY")
  llm = LLM.of(
    "openrouter",
    model_name="meta-llama/llama-3.1-8b-instruct",
    api_key=api_key
  )

  response = llm.call_llm(prompt)
  print(response)