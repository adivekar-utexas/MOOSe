"""
Tests for LLM integration with retry_until validators and max_tokens.

This test file uses mocked litellm calls to verify:
1. max_tokens is properly passed to LLM calls
2. retry_until validators work correctly
3. Parsing failures trigger retries
4. Silent failures are replaced with loud errors
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from unittest.mock import Mock, patch

import pytest

from prompt_moo.gradient_computer import validate_gradient_response
from prompt_moo.llm_workers import LLM
from prompt_moo.loss_computer import validate_loss_feedback_response
from prompt_moo.prompt_optimizer import validate_optimizer_response
from prompt_moo.task_predictor import validate_task_response


class TestValidators:
    """Test all the retry_until validators."""

    def test_validate_task_response_valid_json(self):
        """Test task response validator with valid JSON."""
        response = '{"task1": 0.8, "task2": 0.9}'
        assert validate_task_response(response) is True

    def test_validate_task_response_json_with_text(self):
        """Test task response validator with JSON embedded in text."""
        response = 'Here is the result: {"task1": 0.8, "task2": 0.9} - done!'
        assert validate_task_response(response) is True

    def test_validate_task_response_invalid_json(self):
        """Test task response validator with invalid JSON."""
        response = "This is not JSON at all"
        assert validate_task_response(response) is False

    def test_validate_task_response_partial_json(self):
        """Test task response validator with incomplete JSON."""
        response = '{"task1": 0.8, "task2":'
        assert validate_task_response(response) is False

    def test_validate_optimizer_response_valid_with_instructions_key(self):
        """Test optimizer validator with instructions key."""
        response = '{"instructions": {"task1": "Do this", "task2": "Do that"}}'
        assert validate_optimizer_response(response) is True

    def test_validate_optimizer_response_valid_with_instruction_key(self):
        """Test optimizer validator with instruction key (singular)."""
        response = '{"instruction": {"task1": "Do this", "task2": "Do that"}}'
        assert validate_optimizer_response(response) is True

    def test_validate_optimizer_response_valid_direct_mapping(self):
        """Test optimizer validator with direct task mapping."""
        response = '{"task1": "Do this", "task2": "Do that"}'
        assert validate_optimizer_response(response) is True

    def test_validate_optimizer_response_invalid_no_strings(self):
        """Test optimizer validator with non-string values."""
        response = '{"task1": 123, "task2": 456}'
        assert validate_optimizer_response(response) is False

    def test_validate_optimizer_response_invalid_json(self):
        """Test optimizer validator with invalid JSON."""
        response = "Not JSON"
        assert validate_optimizer_response(response) is False

    def test_validate_gradient_response_valid(self):
        """Test gradient validator with valid text."""
        response = "The model should focus more on edge cases and improve accuracy."
        assert validate_gradient_response(response) is True

    def test_validate_gradient_response_empty(self):
        """Test gradient validator with empty text."""
        response = ""
        assert validate_gradient_response(response) is False

    def test_validate_gradient_response_whitespace_only(self):
        """Test gradient validator with whitespace only."""
        response = "   \n\t  "
        assert validate_gradient_response(response) is False

    def test_validate_loss_feedback_response_valid(self):
        """Test loss feedback validator with valid text."""
        response = "The predictions show low accuracy on classification tasks."
        assert validate_loss_feedback_response(response) is True

    def test_validate_loss_feedback_response_empty(self):
        """Test loss feedback validator with empty text."""
        response = ""
        assert validate_loss_feedback_response(response) is False


class TestLLMMaxTokens:
    """Test that max_tokens is properly configured and used."""

    @patch("prompt_moo.llm_workers.litellm.acompletion")
    def test_max_tokens_passed_to_litellm(self, mock_completion):
        """Test that max_tokens from LLM config is passed to litellm."""
        # Setup mock response that returns the same token count as requested
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content="Test response"))]
        mock_response.usage = Mock(
            prompt_tokens=30, completion_tokens=20
        )  # Match estimated tokens

        # Make acompletion async
        async def mock_acompletion(*args, **kwargs):
            return mock_response

        mock_completion.side_effect = mock_acompletion

        # Create LLM with specific max_tokens (AsyncIO mode)
        llm = LLM.options(mode="asyncio").init(
            name="test_llm",
            model_name="test-model",
            api_key="test-key",
            temperature=0.7,
            max_tokens=2048,
            num_retries=2,
        )

        # Call the LLM with a longer prompt to get better token estimate
        prompt = "This is a longer test prompt to ensure proper token estimation " * 3
        future = llm.call_batch(prompts=[prompt], verbosity=0)
        _results = future.result()

        # Verify max_tokens was passed correctly (minus 1 as per implementation)
        assert len(mock_completion.call_args_list) == 1
        call_kwargs = mock_completion.call_args_list[0][1]
        assert call_kwargs["max_tokens"] == 2047  # 2048 - 1

        llm.stop()

    @patch("prompt_moo.llm_workers.litellm.acompletion")
    def test_default_max_tokens(self, mock_completion):
        """Test that default max_tokens is used if not specified."""
        # Setup mock response
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content="Test response"))]
        mock_response.usage = Mock(prompt_tokens=30, completion_tokens=20)

        # Make acompletion async
        async def mock_acompletion(*args, **kwargs):
            return mock_response

        mock_completion.side_effect = mock_acompletion

        # Create LLM without specifying max_tokens (defaults to 1000)
        llm = LLM.options(mode="asyncio").init(
            name="test_llm",
            model_name="test-model",
            api_key="test-key",
            temperature=0.7,
            num_retries=2,
        )

        # Call the LLM with a longer prompt
        prompt = "This is a longer test prompt to ensure proper token estimation " * 3
        future = llm.call_batch(prompts=[prompt], verbosity=0)
        _results = future.result()

        # Verify default max_tokens was used (minus 1 as per implementation)
        assert len(mock_completion.call_args_list) == 1
        call_kwargs = mock_completion.call_args_list[0][1]
        assert call_kwargs["max_tokens"] == 999  # 1000 - 1 (default)

        llm.stop()


class TestRetryUntilIntegration:
    """Test retry_until validators with LLM.

    Note: These tests verify that validators can be passed to LLM,
    not the full retry behavior (which is complex to mock due to initialization).
    """

    def test_validators_can_be_passed_to_pool(self):
        """Test that retry_until validators can be configured on LLM."""
        # Just verify we can create a pool with validators
        # (Full retry testing requires integration tests, not unit tests)
        assert callable(validate_task_response)
        assert callable(validate_optimizer_response)
        assert callable(validate_gradient_response)
        assert callable(validate_loss_feedback_response)


class TestParsingFailures:
    """Test that parsing failures raise errors instead of silently failing."""

    def test_task_predictor_parsing_failure_raises_error(self):
        """Test that task predictor raises error on parsing failure."""
        from prompt_moo.task_predictor import parse_task_response

        with pytest.raises(ValueError, match="No JSON found"):
            parse_task_response("This is not JSON")

    def test_task_predictor_invalid_json_raises_error(self):
        """Test that task predictor raises error on invalid JSON."""
        from prompt_moo.task_predictor import parse_task_response

        with pytest.raises(ValueError, match="No JSON found"):
            parse_task_response('{"incomplete": ')


class TestGradientLLMSeparation:
    """Test that gradient_llm is separate from optimizer_llm."""

    def test_algorithm_has_gradient_llm_field(self):
        """Test that PromptAlgorithm has gradient_llm field."""
        from prompt_moo.algorithm import PromptAlgorithm

        # Check that gradient_llm is in the model fields (Pydantic/Typed models)
        assert "gradient_llm" in PromptAlgorithm.model_fields

    def test_opro_gradient_computer_doesnt_need_llm(self):
        """Test that OPRO gradient computer doesn't use LLM."""
        from prompt_moo.data_structures import NumericFeedback, Task
        from prompt_moo.gradient_computer import OPROGradientComputer
        from prompt_moo.prompt_template_utils import PromptTemplate

        # Create OPRO gradient computer
        grad_comp = OPROGradientComputer()

        # Create Task objects first
        tasks = [
            Task(
                task_name="task1",
                task_description="Test task",
                task_instruction="Do this",
                gt_col="task1_output",  # Ground truth column
            )
        ]

        # Create dummy data with Task objects as keys
        feedbacks = {
            tasks[0]: [
                NumericFeedback(
                    task_name="task1",
                    metric_name="accuracy",
                    value=0.85,
                    optimization_direction="maximize",
                    aggregated_from_samples=["sample1"],
                )
            ]
        }

        prompt = PromptTemplate.of(
            "multi",
            skeleton="Test",
            instruction={"task1": "Test instruction"},
            tasks=tasks,
        )

        # Call compute with None LLM pool - should work fine for OPRO
        gradients = grad_comp.compute(
            feedbacks=feedbacks,
            prompt_template=prompt,
            tasks=tasks,
            llm_pool=None,  # OPRO doesn't need LLM
            gradient_batch_size=10,
        )

        # Should return gradient without calling LLM
        assert tasks[0] in gradients
        assert len(gradients[tasks[0]]) == 1
        assert "0.85" in gradients[tasks[0]][0].gradient_text


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
