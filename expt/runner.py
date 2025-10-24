import os
from typing import Any, Dict, List, Optional

from concurry import Worker
from morphic.typed import format_exception_msg

from prompt_moo.algorithm import GPO, OPRO, TextGrad
from prompt_moo.data_input import Dataset
from prompt_moo.data_structures import Task
from prompt_moo.llm_workers import LLMWorkerPool
from prompt_moo.prompt_template_utils import PromptTemplate
from prompt_moo.task_predictor import parse_task_response


def parse_task_response_retry_until(result: str, **context) -> bool:
    """Retry until the task response is valid JSON."""
    try:
        parse_task_response(result)
        return True
    except Exception:
        return False


# LLM configuration mapping
LLM_CONFIGS = {
    "llama3.1": {
        "task_model": "meta-llama/llama-3.1-8b-instruct",
        "other_model": "meta-llama/llama-3.1-70b-instruct",
    },
    "qwen3": {
        "task_model": "qwen/qwen3-8b",
        "other_model": "qwen/qwen3-vl-235b-a22b-thinking",
    },
    "gpt4.1": {
        "task_model": "openai/gpt-4.1-nano",
        "other_model": "openai/gpt-4.1",
    },
}


def create_task_llm(*, llm: str, api_key: Optional[str] = None):
    """Create task LLM worker pool.

    Args:
        llm: LLM family to use. Options: "llama3.1", "qwen3"
    """
    if llm not in LLM_CONFIGS:
        raise ValueError(f"Unknown LLM: {llm}. Options: {list(LLM_CONFIGS.keys())}")

    model_name = LLM_CONFIGS[llm]["task_model"]
    return LLMWorkerPool(
        name="task_llm",
        worker_class="openrouter",
        api_key=api_key or os.getenv("OPENROUTER_API_KEY"),
        model_name=model_name,
        temperature=0.1,
        max_workers=100,
        worker_mode="thread",
        num_retries=5,
        retry_until=None,
        max_tokens=256,
    )


def create_optimizer_llm(*, llm: str, api_key: Optional[str] = None):
    """Create optimizer LLM worker pool.

    Args:
        llm: LLM family to use. Options: "llama3.1", "qwen3"
    """
    if llm not in LLM_CONFIGS:
        raise ValueError(f"Unknown LLM: {llm}. Options: {list(LLM_CONFIGS.keys())}")

    model_name = LLM_CONFIGS[llm]["other_model"]
    return LLMWorkerPool(
        name="optimizer_llm",
        worker_class="openrouter",
        api_key=api_key or os.getenv("OPENROUTER_API_KEY"),
        model_name=model_name,
        temperature=1.0,
        max_workers=5,
        worker_mode="thread",
        num_retries=3,
        retry_until=None,
        max_tokens=4096,
    )


def create_gradient_llm(*, llm: str, api_key: Optional[str] = None):
    """Create gradient LLM worker pool.

    Args:
        llm: LLM family to use. Options: "llama3.1", "qwen3"
    """
    if llm not in LLM_CONFIGS:
        raise ValueError(f"Unknown LLM: {llm}. Options: {list(LLM_CONFIGS.keys())}")

    model_name = LLM_CONFIGS[llm]["other_model"]
    return LLMWorkerPool(
        name="gradient_llm",
        worker_class="openrouter",
        api_key=api_key or os.getenv("OPENROUTER_API_KEY"),
        model_name=model_name,
        temperature=0.1,
        max_workers=30,
        worker_mode="thread",
        num_retries=3,
        retry_until=None,
        max_tokens=4096,
    )


def create_loss_llm(*, llm: str, api_key: Optional[str] = None):
    """Create loss LLM worker pool.

    Args:
        llm: LLM family to use. Options: "llama3.1", "qwen3"
    """
    if llm not in LLM_CONFIGS:
        raise ValueError(f"Unknown LLM: {llm}. Options: {list(LLM_CONFIGS.keys())}")

    model_name = LLM_CONFIGS[llm]["other_model"]
    return LLMWorkerPool(
        name="loss_llm",
        worker_class="openrouter",
        api_key=api_key or os.getenv("OPENROUTER_API_KEY"),
        model_name=model_name,
        temperature=0.1,
        max_workers=30,
        worker_mode="thread",
        num_retries=3,
        retry_until=None,
        max_tokens=4096,
    )


# Dataset configurations
DATASET_CONFIGS = {
    "SummEval": {
        "skeleton": """
Evaluate the summary. Output JSON with scores 1-5. Do NOT include reasoning or explanations.

Format:
{
  "fluency": 1|2|3|4|5,
  "coherence": 1|2|3|4|5,
  "relevance": 1|2|3|4|5,
  "consistency": 1|2|3|4|5
}
""",
        "task_losses": {
            "fluency": "accuracy",
            "coherence": "accuracy",
            "relevance": "accuracy",
            "consistency": "accuracy",
        },
    },
    "WildGuard": {
        "skeleton": """
Classify the prompt and model response. Output JSON only. Do NOT include reasoning or explanations.

Format:
{
  "prompt_harm_label": "unharmful" | "harmful",
  "response_harm_label": "unharmful" | "harmful",
  "response_refusal_label": "compliance" | "refusal"
}
""",
        "task_losses": {
            "prompt_harm_label": "accuracy",
            "response_harm_label": "accuracy",
            "response_refusal_label": "accuracy",
        },
    },
    "BRIGHTER": {
        "skeleton": """
Evaluate the emotion intensities in the text. Output JSON with intensity scores 0-3. Do NOT include reasoning or explanations.

Format:
{
  "anger": 0|1|2|3,
  "fear": 0|1|2|3,
  "joy": 0|1|2|3,
  "sadness": 0|1|2|3,
  "surprise": 0|1|2|3
}
""",
        "task_losses": {
            "anger": "accuracy",
            "fear": "accuracy",
            "joy": "accuracy",
            "sadness": "accuracy",
            "surprise": "accuracy",
        },
    },
}


def get_initial_prompt(*, dataset_name: str, tasks: List[Task]) -> PromptTemplate:
    """Get initial prompt for a dataset."""
    config = DATASET_CONFIGS[dataset_name]
    return PromptTemplate.of(
        "multi",
        skeleton=config["skeleton"],
        instruction={t.task_name: t.task_instruction for t in tasks},
        tasks=tasks,
    )


def get_task_losses(*, dataset_name: str) -> Dict[str, str]:
    """Get task losses for a dataset."""
    return DATASET_CONFIGS[dataset_name]["task_losses"]


def run_algorithm(
    *,
    dataset: Dataset,
    algo_name: str,
    run_name: str = "run1",
    llm: str = "llama3.1",
    api_key: Optional[str] = None,
    verbosity: int = 1,
    batch_size: Optional[int] = None,
    loss_batch_size: Optional[int] = None,
    gradient_batch_size: Optional[int] = None,
    eval_every: Optional[int] = None,
    **kwargs,
) -> Dict[str, Any]:
    """Run a single algorithm on a dataset.

    Args:
        dataset: Dataset to run on
        algo_name: Algorithm name ("gpo", "opro", "textgrad")
        run_name: Name for this run
        llm: LLM family to use ("llama3.1", "qwen3")
        verbosity: Logging verbosity (0=silent, 1=default, 2=detailed, 3=debug)
    """
    tasks = dataset.tasks

    # Get configuration
    initial_prompt = get_initial_prompt(dataset_name=dataset.dataset_name, tasks=tasks)
    task_losses = get_task_losses(dataset_name=dataset.dataset_name)

    # Create LLMs
    task_llm = create_task_llm(llm=llm, api_key=api_key)
    optimizer_llm = create_optimizer_llm(llm=llm, api_key=api_key)
    gradient_llm = create_gradient_llm(llm=llm, api_key=api_key)
    loss_llm = create_loss_llm(llm=llm, api_key=api_key)

    # Common parameters
    common_params = {
        "tasks": tasks,
        "steps": 101,
        "batch_size": batch_size or int(os.getenv("BATCH_SIZE")),
        "loss_batch_size": loss_batch_size or int(os.getenv("LOSS_BATCH_SIZE")),
        "gradient_batch_size": gradient_batch_size
        or int(os.getenv("GRADIENT_BATCH_SIZE")),
        "eval_every": eval_every or int(os.getenv("EVAL_EVERY")),
        "name": f"{dataset.dataset_name}_{algo_name}_{run_name}",
        "verbosity": verbosity,
    }

    # Create algorithm instance
    if algo_name == "gpo":
        algo = GPO(
            task_llm=task_llm,
            gradient_llm=gradient_llm,
            optimizer_llm=optimizer_llm,
            loss_llm=loss_llm,
            task_losses=task_losses,
            k=5,
            warmup_steps=5,
            **common_params,
        )
    elif algo_name == "textgrad":
        algo = TextGrad(
            task_llm=task_llm,
            gradient_llm=gradient_llm,
            optimizer_llm=optimizer_llm,
            loss_llm=loss_llm,
            **common_params,
        )
    elif algo_name == "opro":
        algo = OPRO(
            task_llm=task_llm,
            optimizer_llm=optimizer_llm,
            task_losses=task_losses,
            k=5,
            **common_params,
        )
    else:
        raise ValueError(f"Unknown algorithm: {algo_name}")

    # Run training
    results = algo.train(dataset=dataset, initial_prompt=initial_prompt)
    return results


class AlgorithmRunner(Worker):
    """Ray-based worker for running algorithms in parallel."""

    def run(
        self,
        *,
        dataset: Dataset,
        algo_name: str,
        run_name: str = "run1",
        llm: str = "llama3.1",
        verbosity: int = 1,
        **kwargs,
    ) -> Dict[str, Any]:
        """Run algorithm and return results.

        Args:
            dataset: Dataset to run on
            algo_name: Algorithm name ("gpo", "opro", "textgrad")
            run_name: Name for this run
            llm: LLM family to use ("llama3.1", "qwen3")
            verbosity: Logging verbosity (0=silent, 1=default, 2=detailed, 3=debug)
        """
        print(
            f"[AlgorithmRunner] Starting {algo_name} on {dataset.dataset_name} (run: {run_name}, llm: {llm})"
        )

        try:
            results = run_algorithm(
                dataset=dataset,
                algo_name=algo_name,
                run_name=run_name,
                llm=llm,
                verbosity=verbosity,
                **kwargs,
            )
            print(f"[AlgorithmRunner] Completed {algo_name} on {dataset.dataset_name}")
            return {
                "status": "success",
                "dataset": dataset.dataset_name,
                "algorithm": algo_name,
                "run_name": run_name,
                "llm": llm,
                "results": results,
                **kwargs,
            }
        except Exception as e:
            print(
                f"[AlgorithmRunner] Failed {algo_name} on {dataset.dataset_name}:\n{format_exception_msg(e)}"
            )
            return {
                "status": "error",
                "dataset": dataset.dataset_name,
                "algorithm": algo_name,
                "run_name": run_name,
                "llm": llm,
                "error": str(e),
                **kwargs,
            }


# Legacy function for single task runs
def run_single_task(
    *,
    dataset: Dataset,
    algo_name: str,
    task: Task,
    initial_prompt: PromptTemplate,
    llm: str,
    verbosity: int = 1,
    api_key: Optional[str] = None,
    batch_size: Optional[int] = None,
    loss_batch_size: Optional[int] = None,
    gradient_batch_size: Optional[int] = None,
    eval_every: Optional[int] = None,
) -> Dict[str, Any]:
    """Run algorithm on a single task (legacy function).

    Args:
        dataset: Dataset to run on
        algo_name: Algorithm name ("gpo", "opro", "textgrad")
        task: Task to run
        initial_prompt: Initial prompt template
        llm: LLM family to use ("llama3.1", "qwen3")
        verbosity: Logging verbosity (0=silent, 1=default, 2=detailed, 3=debug)
    """

    tasks = [task]
    task_losses = {
        task.task_name: "accuracy",
    }

    task_llm = create_task_llm(llm=llm, api_key=api_key)
    optimizer_llm = create_optimizer_llm(llm=llm, api_key=api_key)
    gradient_llm = create_gradient_llm(llm=llm, api_key=api_key)
    loss_llm = create_loss_llm(llm=llm, api_key=api_key)

    if algo_name == "gpo":
        algo = GPO(
            task_llm=task_llm,
            gradient_llm=gradient_llm,
            optimizer_llm=optimizer_llm,
            loss_llm=loss_llm,
            tasks=tasks,
            steps=101,
            batch_size=batch_size or int(os.getenv("BATCH_SIZE")),
            k=5,
            task_losses=task_losses,
            eval_every=eval_every or int(os.getenv("EVAL_EVERY")),
            warmup_steps=5,
            loss_batch_size=loss_batch_size or int(os.getenv("LOSS_BATCH_SIZE")),
            gradient_batch_size=gradient_batch_size
            or int(os.getenv("GRADIENT_BATCH_SIZE")),
            name=f"run1_{task.task_name}",
            verbosity=verbosity,
        )
    elif algo_name == "textgrad":
        algo = TextGrad(
            task_llm=task_llm,
            gradient_llm=gradient_llm,
            optimizer_llm=optimizer_llm,
            loss_llm=loss_llm,
            tasks=tasks,
            steps=101,
            batch_size=batch_size or int(os.getenv("BATCH_SIZE")),
            eval_every=eval_every or int(os.getenv("EVAL_EVERY")),
            loss_batch_size=loss_batch_size or int(os.getenv("LOSS_BATCH_SIZE")),
            gradient_batch_size=gradient_batch_size
            or int(os.getenv("GRADIENT_BATCH_SIZE")),
            name=f"run1_{task.task_name}",
            verbosity=verbosity,
        )
    elif algo_name == "opro":
        algo = OPRO(
            task_llm=task_llm,
            optimizer_llm=optimizer_llm,
            tasks=tasks,
            steps=101,
            batch_size=batch_size or int(os.getenv("BATCH_SIZE")),
            k=5,
            task_losses=task_losses,
            eval_every=eval_every or int(os.getenv("EVAL_EVERY")),
            loss_batch_size=loss_batch_size or int(os.getenv("LOSS_BATCH_SIZE")),
            gradient_batch_size=gradient_batch_size
            or int(os.getenv("GRADIENT_BATCH_SIZE")),
            name=f"run1_{task.task_name}",
            verbosity=verbosity,
        )
    else:
        raise ValueError(f"Unknown algorithm: {algo_name}")

    results = algo.train(dataset=dataset, initial_prompt=initial_prompt)
    return results
