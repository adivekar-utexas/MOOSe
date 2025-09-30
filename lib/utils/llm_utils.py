import os, litellm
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

  def call_llm(self, prompt: str):
    model = "openrouter/" + self.model_name
    litellm.api_key = self.api_key
    messages = [{"role" : "user", "content" : prompt}]
    response = litellm.completion(model=model, messages=messages, api_key=litellm.api_key)
    return response["choices"][0]["message"]["content"]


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