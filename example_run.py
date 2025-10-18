"""
Example: Running OPRO Algorithm with the New Architecture

This script demonstrates how to use the refactored OPRO implementation
with the new modular architecture.
"""

import os
from dotenv import load_dotenv

from src.algorithm import OPRO
from src.data_input import Dataset
from src.llm_workers import LLMWorkerPool
from src.tasks_utils import Task
from src.prompt_template_utils import PromptTemplate
from src.observability import Observability

# Load environment variables
load_dotenv("_env")

def main():
    """Run OPRO optimization on SummEval dataset."""
    
    # 1. Define Tasks
    print("=" * 80)
    print("Step 1: Defining Tasks")
    print("=" * 80)
    
    tasks = [
        Task(
            task_name="fluency",
            task_description="Rate text fluency 1-5, grammar and readability",
            task_instruction="Check grammar, clarity, and readability",
        ),
        Task(
            task_name="coherence",
            task_description="Rate logical flow 1-5",
            task_instruction="Assess the logical flow and connectedness of sentences",
        ),
        Task(
            task_name="consistency",
            task_description="Rate factual accuracy 1-5",
            task_instruction="Evaluate the factual correctness of the summary",
        ),
        Task(
            task_name="relevance",
            task_description="Rate key points coverage 1-5",
            task_instruction="Focus on capturing all key points and essential information",
        ),
    ]
    
    for task in tasks:
        print(f"  - {task.task_name}: {task.task_description}")
    
    # 2. Create LLM Worker Pools
    print("\n" + "=" * 80)
    print("Step 2: Creating LLM Worker Pools")
    print("=" * 80)
    
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY not found in environment. Check your _env file.")
    
    # Task LLM: For making predictions
    task_llm = LLMWorkerPool(
        name="task_llm",
        worker_class="openrouter",
        model_name="meta-llama/llama-3.1-8b-instruct",
        api_key=api_key,
        max_workers=10,  # Start with fewer workers for testing
        calls_per_minute=100,
        input_tokens_per_minute=50_000,
        output_tokens_per_minute=5_000,
        temperature=0.3,
        prompts={
            "task_prompt": """Evaluate the following summary based on the provided tasks.

Tasks:
{tasks}

Original Text:
{original_text}

Summary to Evaluate:
{summary}

Provide scores for each task (1-5). Output ONLY a JSON object with this format:
{{"fluency": <score>, "coherence": <score>, "consistency": <score>, "relevance": <score>}}
"""
        }
    )
    print(f"  ✓ Task LLM: {task_llm.worker_class} - {task_llm.model_name}")
    print(f"    Workers: {task_llm.max_workers}, Rate: {task_llm.calls_per_minute} calls/min")
    
    # Optimizer LLM: For improving prompts
    optimizer_llm = LLMWorkerPool(
        name="optimizer_llm",
        worker_class="openrouter",
        model_name="meta-llama/llama-3.1-8b-instruct",
        api_key=api_key,
        max_workers=5,
        calls_per_minute=50,
        input_tokens_per_minute=25_000,
        output_tokens_per_minute=2_500,
        temperature=0.7,
        prompts={
            "optimizer_prompt": """You are a prompt optimization expert. Given the current prompt and performance feedback, suggest an improved prompt.

Current Prompt:
{current_prompt}

Performance Feedback:
{feedback}

Suggest an improved prompt that addresses the issues. Output ONLY the improved prompt text, no explanations.
"""
        }
    )
    print(f"  ✓ Optimizer LLM: {optimizer_llm.worker_class} - {optimizer_llm.model_name}")
    print(f"    Workers: {optimizer_llm.max_workers}, Rate: {optimizer_llm.calls_per_minute} calls/min")
    
    # 3. Create Initial Prompt Template
    print("\n" + "=" * 80)
    print("Step 3: Creating Initial Prompt Template")
    print("=" * 80)
    
    evaluation_skeleton = """
Evaluation Prompt for Summary Quality

Evaluate summaries based on multiple criteria with 1-5 scoring.
Your output must be strictly JSON format:

{
  "fluency": 1|2|3|4|5,
  "coherence": 1|2|3|4|5,
  "consistency": 1|2|3|4|5,
  "relevance": 1|2|3|4|5
}

Do NOT include any other text besides the JSON.
"""
    
    initial_prompt = PromptTemplate.of(
        "multi",
        skeleton=evaluation_skeleton,
        instruction={task.task_name: task.task_instruction for task in tasks},
        tasks=tasks
    )
    print("  ✓ Initial prompt template created")
    print(f"    Skeleton length: {len(evaluation_skeleton)} chars")
    
    # 4. Load Dataset
    print("\n" + "=" * 80)
    print("Step 4: Loading Dataset")
    print("=" * 80)
    
    dataset = Dataset.get_subclass("SummEval")
    print(f"  ✓ Dataset: {dataset.dataset_name}")
    print(f"    Train size: {dataset.train_size}")
    print(f"    Test size: {dataset.test_size}")
    
    # 5. Configure OPRO Algorithm
    print("\n" + "=" * 80)
    print("Step 5: Configuring OPRO Algorithm")
    print("=" * 80)
    
    # Configure loss functions for each task
    loss_computer_config = {
        "name": "opro",
        "loss_functions": {
            task.task_name: {
                "name": "accuracy",
                "use_loss_llm": False,  # Set to True if you want textual feedback
            }
            for task in tasks
        }
    }
    
    gradient_computer_config = {
        "name": "opro",
        "prompt_template": "optimizer_prompt"
    }
    
    prompt_optimizer_config = {
        "name": "opro",
        "prompt_template": "optimizer_prompt"
    }
    
    # Create OPRO instance
    opro = OPRO(
        name="opro_summeval",
        task_llm=task_llm,
        optimizer_llm=optimizer_llm,
        loss_llm=None,  # Optional: add if using textual feedback
        tasks=tasks,
        initial_prompt_template=initial_prompt,
        steps=3,  # Start with just 3 steps for testing
        batch_size=5,  # Small batch for testing
        loss_batch_size=2,
        gradient_batch_size=2,
        k=2,  # Track top-2 prompts
        task_losses={task.task_name: "accuracy" for task in tasks},
        loss_computer=loss_computer_config,
        gradient_computer=gradient_computer_config,
        prompt_optimizer=prompt_optimizer_config,
        observability=Observability(run_id="test_run", output_dir="outputs")
    )
    
    print(f"  ✓ OPRO configured")
    print(f"    Steps: {opro.steps}")
    print(f"    Batch size: {opro.batch_size}")
    print(f"    Top-k tracking: {opro.k}")
    
    # 6. Run Training
    print("\n" + "=" * 80)
    print("Step 6: Running OPRO Training")
    print("=" * 80)
    print()
    
    try:
        results = opro.train(dataset)
        
        # 7. Display Results
        print("\n" + "=" * 80)
        print("Step 7: Training Complete - Results")
        print("=" * 80)
        
        print(f"\n✓ Training completed successfully!")
        print(f"  Output directory: {opro.observability.output_dir}/{opro.observability.run_id}")
        print(f"  Best prompt trajectory length: {len(opro.trajectory.trajectory)}")
        
        if opro.trajectory.get_best_prompt():
            best = opro.trajectory.get_best_prompt()
            print(f"\n  Best Prompt Template:")
            print(f"  {'-' * 76}")
            print(f"  {best.template[:200]}...")
            print(f"  {'-' * 76}")
        
    except Exception as e:
        print(f"\n✗ Error during training: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 80)
    print("Done!")
    print("=" * 80)


if __name__ == "__main__":
    main()

