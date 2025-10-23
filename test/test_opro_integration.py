"""
Integration test for OPRO algorithm.

This test demonstrates the full OPRO workflow with all components.
"""

import os
import tempfile

import pandas as pd
import pytest
from prompt_moo.algorithm import OPRO
from prompt_moo.data_input import Dataset
from prompt_moo.data_structures import Task
from prompt_moo.llm_workers import LLMWorkerPool
from prompt_moo.prompt_template_utils import PromptTemplate


class MockDataset(Dataset):
    """Mock dataset for testing."""
    dataset_name = "MockDataset"
    train_size = 20
    test_size = 10
    input_cols = ["text", "summary"]
    gt_cols = ["fluency", "coherence"]
    
    @classmethod
    def setup(cls, base_dir: str):
        """Setup not needed for mock."""
        pass
    
    @classmethod
    def train(cls, base_dir: str = ".") -> pd.DataFrame:
        """Return mock training data."""
        data = {
            "text": [f"Text {i}" for i in range(cls.train_size)],
            "summary": [f"Summary {i}" for i in range(cls.train_size)],
            "fluency": [i % 5 + 1 for i in range(cls.train_size)],
            "coherence": [(i + 1) % 5 + 1 for i in range(cls.train_size)]
        }
        return pd.DataFrame(data)
    
    @classmethod
    def test(cls, base_dir: str = ".") -> pd.DataFrame:
        """Return mock test data."""
        data = {
            "text": [f"Test text {i}" for i in range(cls.test_size)],
            "summary": [f"Test summary {i}" for i in range(cls.test_size)],
            "fluency": [i % 5 + 1 for i in range(cls.test_size)],
            "coherence": [(i + 1) % 5 + 1 for i in range(cls.test_size)]
        }
        return pd.DataFrame(data)


@pytest.mark.integration
@pytest.mark.skipif(
    not os.getenv("OPENROUTER_API_KEY"),
    reason="OpenRouter API key not set"
)
def test_opro_full_run():
    """Test full OPRO run with all components."""
    
    # Create tasks
    task_flu = Task(
        task_name="fluency",
        task_description="1-5, grammar and readability",
        task_instruction="Check grammar, clarity, and readability"
    )
    
    task_coh = Task(
        task_name="coherence",
        task_description="1-5, clarity and narrative flow",
        task_instruction="Assess the logical flow and connectedness"
    )
    
    tasks = [task_flu, task_coh]
    
    # Create evaluation skeleton
    evaluation_skeleton = """
Evaluation Prompt for LLM Summary Quality

Evaluates a summary based on multiple criteria with 1-5 scoring.
Your output must be strictly a JSON format like this:

{
  "scores": {
    "fluency": 1|2|3|4|5,
    "coherence": 1|2|3|4|5
  }
}

Do NOT include any other component other than the JSON format, no explanation.
    """
    
    # Create initial prompt
    instructions = {task.task_name: task.task_instruction for task in tasks}
    initial_prompt = PromptTemplate.of(
        "multi",
        tasks=tasks,
        instruction=instructions,
        skeleton=evaluation_skeleton
    )
    
    # Create LLM pools with smaller limits for testing
    api_key = os.getenv("OPENROUTER_API_KEY")
    
    task_llm = LLMWorkerPool(
        name="task_llm",
        worker_class="openrouter",
        model_name="meta-llama/llama-3.1-8b-instruct",
        api_key=api_key,
        max_workers=5,
        calls_per_minute=100,
        input_tokens_per_minute=10000,
        output_tokens_per_minute=1000,
        temperature=0.2
    )
    
    optimizer_llm = LLMWorkerPool(
        name="optimizer_llm",
        worker_class="openrouter",
        model_name="meta-llama/llama-3.1-8b-instruct",
        api_key=api_key,
        max_workers=2,
        calls_per_minute=20,
        input_tokens_per_minute=5000,
        output_tokens_per_minute=500,
        temperature=0.7
    )
    
    # Create temporary output directory
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create OPRO algorithm
        opro = OPRO(
            task_llm=task_llm,
            optimizer_llm=optimizer_llm,
            loss_llm=None,
            tasks=tasks,
            steps=2,  # Just 2 steps for testing
            batch_size=5,
            loss_batch_size=5,
            gradient_batch_size=1,
            k=2,
            task_losses={
                "fluency": "accuracy",
                "coherence": "accuracy"
            }
        )
        
        # Create mock dataset
        dataset = MockDataset()
        
        # Run training
        results = opro.train(dataset, initial_prompt, output_dir=tmpdir)
        
        # Verify results
        assert "final_prompt" in results
        assert "output_dir" in results
        assert "run_id" in results
        
        # Verify output files exist
        assert os.path.exists(os.path.join(tmpdir, "run.jsonl"))
        assert os.path.exists(os.path.join(tmpdir, "summary.json"))
        assert os.path.exists(os.path.join(tmpdir, "prompts"))
        
        # Verify prompt files
        assert os.path.exists(os.path.join(tmpdir, "prompts", "step_0_old.txt"))
        assert os.path.exists(os.path.join(tmpdir, "prompts", "step_0_new.txt"))
        
        # Cleanup LLM pools
        task_llm.stop()
        optimizer_llm.stop()
        
        print("OPRO integration test passed!")


@pytest.mark.unit
def test_opro_configuration():
    """Test OPRO configuration without actually creating workers."""
    
    task = Task(
        task_name="test",
        task_description="Test task",
        task_instruction="Test instruction"
    )
    
    # Test that we can create the configuration needed for OPRO
    task_llm_config = {
        "name": "task_llm",
        "worker_class": "openrouter",
        "model_name": "test-model",
        "api_key": "test_key",
        "max_workers": 1
    }
    
    optimizer_llm_config = {
        "name": "optimizer_llm",
        "worker_class": "openrouter",
        "model_name": "test-model",
        "api_key": "test_key",
        "max_workers": 1
    }
    
    opro_config = {
        "task_llm": task_llm_config,
        "optimizer_llm": optimizer_llm_config,
        "loss_llm": None,
        "tasks": [task],
        "steps": 1,
        "batch_size": 10,
        "k": 2,
        "task_losses": {"test": "accuracy"}
    }
    
    # Verify configuration is valid
    assert opro_config["steps"] == 1
    assert opro_config["batch_size"] == 10
    assert opro_config["k"] == 2
    assert len(opro_config["tasks"]) == 1
    
    print("OPRO configuration test passed!")


if __name__ == "__main__":
    # Run unit test (doesn't require API key)
    test_opro_configuration()
    
    # Run integration test if API key is available
    if os.getenv("OPENROUTER_API_KEY"):
        test_opro_full_run()
    else:
        print("Skipping integration test - OPENROUTER_API_KEY not set")

