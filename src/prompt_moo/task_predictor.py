"""
Task Predictor: Transforms dataset samples into predictions using LLM.

This is Step 1 of the optimization pipeline.
"""

import json
from abc import ABC, abstractmethod
from typing import List

from morphic import Registry, Typed

from .data_structures import Batch, PredictionResult
from .llm_workers import LLMWorkerPool
from .prompt_template_utils import PromptTemplate


class TaskPredictor(Typed, Registry, ABC):
    """Transforms dataset samples into predictions.

    This is a transformer component that takes a batch of samples and produces predictions.
    """

    _allow_subclass_override = True

    @abstractmethod
    def predict(
        self,
        batch: Batch,
        prompt_template: PromptTemplate,
        llm_pool: LLMWorkerPool,
        **kwargs,
    ) -> List[PredictionResult]:
        """Generate predictions for batch.

        Args:
            batch: Batch of dataset samples to predict on
            prompt_template: Current prompt template to use
            llm_pool: LLM worker pool for making predictions
            **kwargs: Algorithm-specific context (e.g., trajectory)

        Returns:
            List of PredictionResult objects, one per sample
        """
        pass


class StandardTaskPredictor(TaskPredictor):
    """Standard implementation: format prompts and call LLM in parallel."""

    aliases = ["standard", "default"]

    def predict(
        self,
        batch: Batch,
        prompt_template: PromptTemplate,
        llm_pool: LLMWorkerPool,
        **kwargs,
    ) -> List[PredictionResult]:
        """Generate predictions for batch using standard prompt formatting.

        Args:
            batch: Batch of dataset samples
            prompt_template: Current prompt template
            llm_pool: LLM worker pool
            **kwargs: Unused, for compatibility

        Returns:
            List of PredictionResult objects
        """
        # Build prompts for each sample
        prompts = []
        for sample in batch.samples:
            prompt = prompt_template.to_str() + "\n\n"
            prompt += "## Sample Point\n"
            for col, val in sample.inputs.items():
                prompt += f"{col}: {val}\n"
            prompts.append(prompt)

        # Parallel LLM calls
        responses = llm_pool.call_batch(prompts)

        # Parse responses into PredictionResult
        results = []
        for sample, response in zip(batch.samples, responses):
            outputs = self._parse_json_response(response)
            results.append(
                PredictionResult(
                    sample_id=sample.sample_id,
                    # task_outputs=outputs.get("scores", {})
                    # if isinstance(outputs, dict)
                    # else {},
                    task_outputs={
                        k: v for k, v in outputs.items() if isinstance(v, (int, float))
                    },
                    raw_response=response,
                )
            )
        return results

    def _parse_json_response(self, response: str) -> dict:
        """Parse JSON from LLM response.

        Args:
            response: Raw LLM response text

        Returns:
            Parsed JSON dict, or {"error": "...", "raw": response} on failure
        """
        # Extract JSON block from response
        start = response.find("{")
        end = response.rfind("}") + 1

        if start == -1 or end == 0:
            return {"error": "No JSON found", "raw": response}

        json_str = response[start:end]
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            return {"error": "Failed to parse JSON", "raw": response}
