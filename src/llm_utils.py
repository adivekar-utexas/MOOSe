import json, litellm, time
import numpy as np
from typing import Dict, Any, List, Optional
from pydantic import confloat, conint
from abc import ABC, abstractmethod
from dotenv import load_dotenv
from morphic import Registry, MutableTyped, Typed
from src.prompt_template_utils import PromptTemplate
from src.asyncio_executor import RestrictedConcurrencyThreadPoolExecutor

load_dotenv("_env")

# ==========================
#        LLM BASE CLASS
# ==========================
class LLM(Typed, Registry, ABC):
  model_name: str
  api_key: str
  max_workers: Optional[conint(gt=0, lt=30)] = 25
  calls_per_minute: Optional[conint(gt=0, lt=150)] = 120

  @abstractmethod
  def call_llm(self, prompt: str):
    pass


# ==========================
#        OPENROUTER LLM
# ==========================
class OpenRouterLLM(LLM):
  aliases = ["openrouter", "OPEN-R"]
  temperature: Optional[confloat(gt=0.0, lt=2.0)] = 0.3
  top_p: Optional[confloat(lt=1.0)] = 0.95
  retries: Optional[conint(lt=11, gt=5)] = 10
  backoff: Optional[confloat(gt=0.5)] = 1.0
  jitter: Optional[confloat(gt=0.2)] = 0.25

  def call_llm_batch(
    self, 
    prompt_template: PromptTemplate, 
    prompt_predictions: List["PromptPrediction"]
  ) -> List[Dict[str, Any]]:
    """
    Concurrently call the LLM for each PromptPrediction using a restricted concurrency executor.
    """
    executor = RestrictedConcurrencyThreadPoolExecutor(
      max_workers=self.max_workers,
      max_calls_per_second=self.calls_per_minute / 60.0,
    )

    futures = [
      executor.submit(pred._get_output, prompt_template, self)
      for pred in prompt_predictions
    ]

    results = []
    for pred, fut in zip(prompt_predictions, futures):
      output = fut.result()
      pred.output = output
      results.append(pred.to_dict())

    return results

  def call_llm(self, prompt: str) -> str:
    if not self.api_key:
      raise ValueError("OPENROUTER_API_KEY environment variable not set.")

    model = "openrouter/" + self.model_name
    litellm.api_key = self.api_key
    messages = [{"role": "user", "content": prompt}]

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
          raise Exception(f"API request failed after {self.retries} retries.") from e

        backoff_time = self.backoff * (2 ** attempt)
        jitter = np.random.uniform(0, backoff_time * self.jitter)
        sleep_duration = backoff_time + jitter
        print(f"Retrying API call in {sleep_duration:.2f} seconds...")
        time.sleep(sleep_duration)

    return ""


# ==========================
#    PROMPT PREDICTION
# ==========================
class PromptPrediction(MutableTyped):
  aliases = ["prompt-preds", "preds"]
  input: Dict[str, Any]
  output: Optional[Dict[str, Any]] = None

  def _get_prompt(self, prompt_template: PromptTemplate) -> str:
    prompt: str = prompt_template.to_str() + "\n\n"
    dependent_vars = self.input.get("dependent_variables", {})
    prompt += "## Sample Point\n"
    prompt += "".join([f"{k} : {v}\n" for k, v in dependent_vars.items()])
    return prompt.strip()

  def _get_output(self, prompt_template: PromptTemplate, llm: LLM) -> Dict[str, Any]:
    prompt = self._get_prompt(prompt_template)
    resp = llm.call_llm(prompt)

    # Extract JSON block from response
    start = resp.find('{')
    end = resp.rfind('}') + 1
    json_str = resp[start:end]
    try:
      return json.loads(json_str)
    except json.JSONDecodeError:
      return {"error": "Failed to parse LLM response", "raw": resp}

  def to_dict(self) -> Dict[str, Any]:
    return {
      "input": self.input,
      "output": self.output,
    }

  def to_str(self, prompt_template: PromptTemplate) -> str:
    return (
      f"Input: {self.input}\n"
      f"Output: {json.dumps(self.output, indent=2)}\n"
      f"Prompt: {self._get_prompt(prompt_template)}\n"
    )
