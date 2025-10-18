# Quick Start Guide

## Installation

```bash
cd /Users/adivekar/workplace/multitask-llm-as-a-judge/PromptMOO
pip install -r requirements.txt
```

## Basic Usage

### 1. Create Your Tasks

```python
from src.tasks_utils import Task

tasks = [
    Task(
        task_name="fluency",
        task_description="Rate text fluency 1-5",
        task_instruction="Check grammar and readability",
        metrics=["accuracy"]
    ),
    Task(
        task_name="coherence",
        task_description="Rate logical flow 1-5", 
        task_instruction="Assess connectedness",
        metrics=["accuracy"]
    )
]
```

### 2. Create LLM Worker Pools

```python
import os
from src.llm_workers import LLMWorkerPool

task_llm = LLMWorkerPool(
    name="task_llm",
    worker_class="openrouter",
    model_name="meta-llama/llama-3.1-8b-instruct",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    max_workers=100,
    calls_per_minute=1000
)

optimizer_llm = LLMWorkerPool(
    name="optimizer_llm",
    worker_class="openrouter", 
    model_name="meta-llama/llama-3.1-8b-instruct",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    max_workers=10,
    calls_per_minute=100
)
```

### 3. Create Initial Prompt

```python
from src.prompt_template_utils import PromptTemplate

initial_prompt = PromptTemplate.of(
    "multi",
    tasks=tasks,
    instruction={
        "fluency": "Rate grammar quality",
        "coherence": "Rate logical flow"
    },
    skeleton="Evaluate the text and provide scores."
)
```

### 4. Run OPRO Algorithm

```python
from src.algorithm import OPRO
from src.data_input import Dataset

# Load your dataset
dataset = Dataset.get_subclass("SummEval")

# Create OPRO instance
opro = OPRO(
    task_llm=task_llm,
    optimizer_llm=optimizer_llm,
    tasks=tasks,
    steps=100,
    batch_size=100,
    k=3,  # Top-3 prompts
    task_losses={"fluency": "accuracy", "coherence": "accuracy"}
)

# Train
results = opro.train(
    dataset=dataset,
    initial_prompt=initial_prompt,
    output_dir="outputs/my_run"
)

# Get best prompt
print("Best prompt:", results["final_prompt"].to_str())
```

## Configuration Options

### LLM Worker Pool

```python
LLMWorkerPool(
    name="my_llm",
    worker_class="openrouter",  # or "mock" for testing
    model_name="meta-llama/llama-3.1-8b-instruct",
    api_key="your_key",
    max_workers=100,  # Parallel workers
    calls_per_minute=1000,  # Rate limit
    input_tokens_per_minute=100_000,
    output_tokens_per_minute=10_000,
    temperature=0.7
)
```

### OPRO Algorithm

```python
OPRO(
    task_llm=task_llm,          # LLM for task predictions
    optimizer_llm=optimizer_llm,  # LLM for optimization
    loss_llm=None,              # Optional: LLM for textual feedback
    tasks=[...],                # List of Task objects
    steps=100,                  # Training steps
    batch_size=100,             # Samples per step
    k=3,                        # Top-k prompt tracking
    task_losses={...}           # Metric per task
)
```

## Output Structure

After running, your output directory will contain:

```
outputs/my_run/
├── run.jsonl           # Structured log of all operations
├── summary.json        # Run configuration and results
└── prompts/
    ├── step_001.txt    # Prompt at each step
    ├── step_002.txt
    └── ...
```

## Testing

### Run All Tests
```bash
pytest test/ -v
```

### Run Specific Component
```bash
pytest test/test_data_structures.py -v
```

### Run Integration Test (needs API key)
```bash
export OPENROUTER_API_KEY="your_key"
pytest test/test_opro_integration.py::test_opro_full_run -v
```

## Common Patterns

### Multi-Objective Optimization

```python
tasks = [
    Task(task_name="task1", ...),
    Task(task_name="task2", ...),
    Task(task_name="task3", ...)
]

# Each task gets separate loss function
opro = OPRO(
    tasks=tasks,
    task_losses={
        "task1": "accuracy",
        "task2": "f1",
        "task3": "lce"
    }
)
```

### Custom Loss Functions

```python
from src.loss_computer import LossFunction

class MyCustomLoss(LossFunction):
    aliases = ["custom"]
    
    def compute_numeric_loss(self, predictions):
        # Your logic here
        return score
```

### Using Mock LLM for Testing

```python
task_llm = LLMWorkerPool(
    name="mock_llm",
    worker_class="mock",  # Use mock instead of real API
    model_name="test",
    api_key="test"
)
```

## Environment Variables

Create a `.env` file or `_env` file:

```bash
OPENROUTER_API_KEY=your_openrouter_key
EXPT_BASE_DIR=./expt  # Path to datasets
```

## Troubleshooting

### Registry Errors
If you see "Key already registered", it's likely from running tests multiple times. Restart your Python kernel.

### Rate Limiting
If you hit rate limits, reduce `calls_per_minute` or `max_workers` in your LLM pool configuration.

### Out of Memory
Reduce `batch_size` or `max_workers` if you run out of memory.

## Next Steps

- See `README.md` for detailed architecture
- See `IMPLEMENTATION_SUMMARY.md` for technical details
- See `IMPLEMENTATION_COMPLETE.md` for full feature list
- Check `test/` directory for more examples

## Support

For issues or questions:
1. Check the inline documentation in source files
2. Look at test files for usage examples
3. Review the comprehensive documentation in README.md

