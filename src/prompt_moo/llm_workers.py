"""
LLM Worker: AsyncIO-based worker for high-throughput LLM calls.

Architecture:
- LLM: AsyncIO worker with async methods for concurrent LLM calls
- Uses litellm.acompletion for async API calls
- Handles rate limiting and token tracking via shared LimitSet
"""

from typing import Any, Dict, List

import litellm
from concurry import Worker, async_gather
from morphic import Typed
from pydantic import Field

# Suppress litellm's verbose info messages
litellm.suppress_debug_info = True


def estimate_tokens(text: str, *, chars_per_token: float = 3.0) -> int:
    """Rough estimate of token count."""
    return int(len(text) // chars_per_token)


class LLM(Worker, Typed):
    """AsyncIO worker for concurrent LLM calls with shared rate limiting.

    This worker:
    - Uses async methods for 10-50x speedup on I/O-bound LLM calls
    - Uses shared limits (passed via .options(limits=...)) across all LLM instances
    - Acquires rate limits once per batch (not per call)
    - Estimates token usage upfront for batch limit acquisition
    - Updates limits with actual token counts from litellm after completion

    Attributes:
        name: Descriptive name for this LLM (e.g., "task_llm", "optimizer_llm")
        model_name: LLM model identifier (e.g., "meta-llama/llama-3.1-8b-instruct")
        api_key: API key for LLM service
        temperature: Sampling temperature (default: 0.7)
        max_tokens: Maximum tokens per generation (default: 1000)

    Note:
        Rate limits should be created externally and passed via .options(limits=...)
        to enable sharing limits across multiple LLM instances.
    """

    name: str = Field(..., description="LLM name")
    model_name: str = Field(..., description="LLM model identifier")
    api_key: str = Field(..., description="API key for LLM service")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1000, ge=1)

    async def call_llm(self, prompt: str, *, verbosity: int = 1) -> Dict[str, Any]:
        """Execute a single async LLM call.

        Args:
            prompt: Text prompt to send to LLM

        Returns:
            Dictionary with:
                - response: Text response from LLM
                - input_tokens: Actual input tokens used
                - output_tokens: Actual output tokens generated

        Raises:
            Exception: If LLM call fails after retries
        """
        if not self.api_key:
            raise ValueError("API key not set")

        model = "openrouter/" + self.model_name
        messages = [{"role": "user", "content": prompt}]

        # Use async completion for concurrent execution
        response = await litellm.acompletion(
            model=model,
            messages=messages,
            api_key=self.api_key,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        # Extract actual token usage from litellm response
        # The response object from litellm always has usage attribute
        usage = response.usage if hasattr(response, "usage") else None
        input_tokens = getattr(usage, "prompt_tokens", 0) if usage else 0
        output_tokens = getattr(usage, "completion_tokens", 0) if usage else 0

        # If no usage info, estimate as fallback
        if input_tokens == 0:
            input_tokens = estimate_tokens(prompt)
        if output_tokens == 0:
            content = response.choices[0].message.content
            output_tokens = estimate_tokens(content)

        if verbosity >= 3:
            print(f"\n[{self.name}] Received response from LLM:")
            print(f"  Input tokens: {input_tokens}\n  Output tokens: {output_tokens}\n")

        return {
            "response": response.choices[0].message.content,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }

    async def call_batch(self, prompts: List[str], *, verbosity: int = 1) -> List[str]:
        """Execute a batch of LLM calls with single limit acquisition.

        This method:
        1. Estimates token usage for the entire batch (for upfront limit acquisition)
        2. Acquires rate limits once (not per call)
        3. Executes all calls concurrently using asyncio.gather
        4. Updates limits with actual token counts from litellm responses

        Args:
            prompts: List of text prompts to send to LLM
            verbosity: 0=silent, 1=default, 2=detailed, 3=debug (with LLM I/O)

        Returns:
            List of text responses from LLM (same order as input)
        """
        if len(prompts) == 0:
            return []

        # Log inputs if verbosity is 3
        if verbosity >= 3:
            print(f"\n[{self.name}] Sending {len(prompts)} prompts to LLM:")
            for i, prompt in enumerate(prompts):
                print(f"  Prompt {i + 1}:\n{prompt}\n")

        # Estimate token usage for the ENTIRE batch upfront
        # Add significant safety margin to account for message structure, system prompts, and tokenizer variations
        # LiteLLM adds substantial overhead (system messages, formatting, etc.)
        batch_input_tokens = 0
        for prompt in prompts:
            estimated = estimate_tokens(prompt)
            # Use 5x multiplier + 50 tokens base overhead per message for safety
            # This accounts for: system messages, JSON formatting, role tags, etc.
            batch_input_tokens += int(estimated * 5.0) + 50

        batch_output_tokens = len(prompts) * self.max_tokens

        # Acquire limits ONCE for the entire batch (from shared LimitSet)
        # self.limits is provided by Worker infrastructure (passed via .options(limits=...))
        requested_usage = {
            "input_tokens": batch_input_tokens,
            "output_tokens": batch_output_tokens,
            "call_count": len(prompts),
        }
        if verbosity >= 3:
            print(f"[{self.name}] Requesting resources: {requested_usage}")
        with self.limits.acquire(requested=requested_usage) as acq:
            if verbosity >= 3:
                print(f"[{self.name}] Acquired resources: {requested_usage}")
            try:
                # Execute all calls concurrently using async_gather
                # This provides 10-50x speedup for I/O-bound LLM calls
                tasks = [
                    self.call_llm(prompt, verbosity=verbosity) for prompt in prompts
                ]
                result_dicts: List[Dict[str, Any]] = await async_gather(
                    tasks,
                    progress=verbosity >= 2,
                )

                # Calculate actual token usage from litellm responses
                actual_input_tokens = 0
                actual_output_tokens = 0

                for result_dict in result_dicts:
                    actual_input_tokens += result_dict["input_tokens"]
                    actual_output_tokens += result_dict["output_tokens"]

                # Update limits with actual usage from litellm
                acq.update(
                    usage={
                        "input_tokens": actual_input_tokens,
                        "output_tokens": actual_output_tokens,
                        "call_count": len(prompts),
                    }
                )

                # Extract text responses for return value
                responses = [result_dict["response"] for result_dict in result_dicts]

                # Log outputs if verbosity is 3
                if verbosity >= 3:
                    print(
                        f"\n[{self.name}] Received {len(responses)} responses from LLM:"
                    )
                    print(
                        f"   Actual token usage: {actual_input_tokens} input + {actual_output_tokens} output"
                    )
                    for i, response in enumerate(responses):
                        print(f"  Response {i + 1}:\n{response}\n")

                return responses

            except Exception as e:
                # On error, update with estimated usage
                acq.update(
                    usage={
                        "input_tokens": batch_input_tokens,
                        "output_tokens": 0,
                        "call_count": 0,
                    }
                )
                raise e
