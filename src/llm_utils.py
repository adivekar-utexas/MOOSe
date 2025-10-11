import litellm, time, json
import numpy as np
from pydantic import confloat, conint
from dotenv import load_dotenv
from morphic import  Registry, Typed
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from src.prompt_template_utils import PromptTemplate

load_dotenv()

class LLM(Typed, Registry, ABC):
  model_name :    str
  api_key :       str

  @abstractmethod
  def call_llm(self, prompt: str):
    pass


class OpenRouterLLM(LLM):
  aliases = ["openrouter", "OPEN-R"]
  temperature : Optional[confloat(gt=0.0, lt=2.0)] = 0.3
  top_p :       Optional[confloat(lt=1.0)] = 0.95
  retries :     Optional[conint(lt=11, gt=5)] = 10
  backoff :     Optional[confloat(gt=0.5)] = 1.0
  jitter :      Optional[confloat(gt=0.2)] = 0.25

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

class PromptPrediction(Typed):
  aliases = ["prompt-preds", "preds"]
  llm : LLM
  prompt_template : PromptTemplate
  input : Dict[str, Any]
  _cached_output : Dict[str, Any] | None = None     ## private cache, not using this greatly increases #LLM calls

  def _get_prompt(self) -> str:
    prompt : str = self.prompt_template.to_str() + "\n\n"

    dependent_vars = self.input.get("dependent_variables", {})

    prompt += "## Sample Point\n"
    prompt += "".join([f"{k} : {v}\n" for k, v in dependent_vars.items()])
    prompt = prompt.strip()
    return prompt

  def _get_output(self) -> Dict[str, Any]:

    if self._cached_output is not None:
      return self._cached_output

    prompt = self._get_prompt()
    # print(f"Calling llm from pred._get_output().")
    resp = self.llm.call_llm(prompt)

    start = resp.find('{')
    end = resp.rfind('}') + 1

    response = resp[start:end]
    self._cached_output = json.loads(response)
    return self._cached_output

  def to_dict(self) -> Dict[str, Any]:
    return {
      "input": self.input,
      "output": self._get_output(),
      "prompt": self._get_prompt(),
      "llm": self.llm,
    }

  def to_str(self) -> str:
    return (
      f"Input: {self.input}\n"
      f"Output: {self._get_output()}\n"
      f"Prompt: {self._get_prompt()}\n"
      # f"LLM: {self.llm}\n"
    )
