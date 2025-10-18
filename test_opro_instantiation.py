"""Test script to verify OPRO instantiation works correctly."""

import sys
import os
from dotenv import load_dotenv

# Add src to path
sys.path.insert(0, '/Users/adivekar/workplace/multitask-llm-as-a-judge/PromptMOO/src/')

# Load environment
load_dotenv("_env")

# Import the classes
from prompt_moo.algorithm import OPRO
from prompt_moo.llm_workers import LLMWorkerPool
from prompt_moo.tasks_utils import Task
from prompt_moo.prompt_template_utils import PromptTemplate

print("=" * 80)
print("Testing OPRO Instantiation")
print("=" * 80)

# 1. Define your task
print("\n1. Creating Task...")
task = Task(
    task_name="fluency",
    task_description="Rate fluency 1-5",
    task_instruction="Check grammar and clarity"
)
print(f"✓ Task created: {task.task_name}")
print(f"  Task type: {type(task)}")
print(f"  Task module: {type(task).__module__}")

# 2. Create LLM pools
print("\n2. Creating LLM Worker Pools...")
task_llm = LLMWorkerPool(
    name="task_llm",
    worker_class="openrouter",
    model_name="meta-llama/llama-3.1-8b-instruct",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    max_workers=10
)
print(f"✓ Task LLM pool created: {task_llm.name}")

optimizer_llm = LLMWorkerPool(
    name="optimizer_llm",
    worker_class="openrouter",
    model_name="meta-llama/llama-3.1-8b-instruct",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    max_workers=5
)
print(f"✓ Optimizer LLM pool created: {optimizer_llm.name}")

# 3. Create initial prompt
print("\n3. Creating Initial Prompt...")
initial_prompt = PromptTemplate.of(
    "multi",
    skeleton="Evaluate the summary. Output JSON with scores 1-5.",
    instruction={"fluency": task.task_instruction},
    tasks=[task]
)
print(f"✓ Initial prompt created")

# 4. Instantiate OPRO
print("\n4. Instantiating OPRO...")
try:
    opro = OPRO(
        task_llm=task_llm,
        optimizer_llm=optimizer_llm,
        tasks=[task],
        steps=5,
        batch_size=10,
        k=3,
        task_losses={"fluency": "accuracy"}
    )
    print(f"✓ OPRO instance created successfully!")
    print(f"  Algorithm: {opro.__class__.__name__}")
    print(f"  Steps: {opro.steps}")
    print(f"  Batch size: {opro.batch_size}")
    print(f"  Top-k: {opro.k}")
    print(f"  Tasks: {[t.task_name for t in opro.tasks]}")
    
    print("\n" + "=" * 80)
    print("✓ ALL TESTS PASSED!")
    print("=" * 80)
    
except Exception as e:
    print(f"✗ OPRO instantiation failed!")
    print(f"  Error: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

