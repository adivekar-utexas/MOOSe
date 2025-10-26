import os
from typing import Any, Dict, List, Optional

from concurry import CallLimit, LimitSet, RateLimit, Worker
from morphic.typed import format_exception_msg

from prompt_moo.algorithm import GPO, OPRO, TextGrad
from prompt_moo.data_input import Dataset
from prompt_moo.data_structures import Task
from prompt_moo.llm_workers import LLM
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


def create_task_llm(
    *, llm: str, api_key: Optional[str] = None, limits: Optional[LimitSet] = None
):
    """Create task LLM (AsyncIO worker for concurrent calls).

    Args:
        llm: LLM family to use. Options: "llama3.1", "qwen3", "gpt4.1"
        api_key: API key for LLM service
        limits: Shared LimitSet for rate limiting (should be shared across all LLMs)
    """
    if llm not in LLM_CONFIGS:
        raise ValueError(f"Unknown LLM: {llm}. Options: {list(LLM_CONFIGS.keys())}")

    model_name = LLM_CONFIGS[llm]["task_model"]
    return LLM.options(
        mode="asyncio",
        num_retries=5,
        limits=limits,  # Pass shared limits
    ).init(
        name="task_llm",
        model_name=model_name,
        api_key=api_key or os.getenv("OPENROUTER_API_KEY"),
        temperature=0.1,
        max_tokens=256,
    )


def create_optimizer_llm(
    *, llm: str, api_key: Optional[str] = None, limits: Optional[LimitSet] = None
):
    """Create optimizer LLM (AsyncIO worker for concurrent calls).

    Args:
        llm: LLM family to use. Options: "llama3.1", "qwen3", "gpt4.1"
        api_key: API key for LLM service
        limits: Shared LimitSet for rate limiting (should be shared across all LLMs)
    """
    if llm not in LLM_CONFIGS:
        raise ValueError(f"Unknown LLM: {llm}. Options: {list(LLM_CONFIGS.keys())}")

    model_name = LLM_CONFIGS[llm]["other_model"]
    return LLM.options(
        mode="asyncio",
        num_retries=3,
        limits=limits,  # Pass shared limits
    ).init(
        name="optimizer_llm",
        model_name=model_name,
        api_key=api_key or os.getenv("OPENROUTER_API_KEY"),
        temperature=1.0,
        max_tokens=4096,
    )


def create_gradient_llm(
    *, llm: str, api_key: Optional[str] = None, limits: Optional[LimitSet] = None
):
    """Create gradient LLM (AsyncIO worker for concurrent calls).

    Args:
        llm: LLM family to use. Options: "llama3.1", "qwen3", "gpt4.1"
        api_key: API key for LLM service
        limits: Shared LimitSet for rate limiting (should be shared across all LLMs)
    """
    if llm not in LLM_CONFIGS:
        raise ValueError(f"Unknown LLM: {llm}. Options: {list(LLM_CONFIGS.keys())}")

    model_name = LLM_CONFIGS[llm]["other_model"]
    return LLM.options(
        mode="asyncio",
        num_retries=3,
        limits=limits,  # Pass shared limits
    ).init(
        name="gradient_llm",
        model_name=model_name,
        api_key=api_key or os.getenv("OPENROUTER_API_KEY"),
        temperature=0.1,
        max_tokens=4096,
    )


def create_loss_llm(
    *, llm: str, api_key: Optional[str] = None, limits: Optional[LimitSet] = None
):
    """Create loss LLM (AsyncIO worker for concurrent calls).

    Args:
        llm: LLM family to use. Options: "llama3.1", "qwen3", "gpt4.1"
        api_key: API key for LLM service
        limits: Shared LimitSet for rate limiting (should be shared across all LLMs)
    """
    if llm not in LLM_CONFIGS:
        raise ValueError(f"Unknown LLM: {llm}. Options: {list(LLM_CONFIGS.keys())}")

    model_name = LLM_CONFIGS[llm]["other_model"]
    return LLM.options(
        mode="asyncio",
        num_retries=3,
        limits=limits,  # Pass shared limits
    ).init(
        name="loss_llm",
        model_name=model_name,
        api_key=api_key or os.getenv("OPENROUTER_API_KEY"),
        temperature=0.1,
        max_tokens=4096,
    )


# Dataset configurations
DATASET_CONFIGS = {
    "SummEval": {
        "skeleton": """
Evaluate the summary. Output JSON with scores 1-5. Do NOT include reasoning or explanations.
Output format (follow this EXACTLY. "|" indicates you must select the most appropriate option)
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
Evaluate the prompt and model response. Output JSON only. Do NOT include reasoning or explanations.
Output format (follow this EXACTLY. "|" indicates you must select the most appropriate option)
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
Output format (follow this EXACTLY. "|" indicates you must select the most appropriate option):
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


def get_single_task_prompt(*, task: Task, dataset_name: str) -> PromptTemplate:
    """Get initial prompt for a single task.
    
    This is useful for running algorithms on individual tasks rather than
    all tasks in a dataset simultaneously.
    
    Args:
        task: The task to create a prompt for
        dataset_name: Name of the dataset (to get the skeleton format)
        
    Returns:
        PromptTemplate configured for this single task
    """
    config = DATASET_CONFIGS[dataset_name]
    return PromptTemplate.of(
        "multi",
        skeleton=config["skeleton"],
        instruction={task.task_name: task.task_instruction},
        tasks=[task],
    )


class AlgorithmRunner(Worker):
    """Ray-based worker for running algorithms in parallel.

    Each AlgorithmRunner instance creates a shared LimitSet that is used by all
    LLM workers it instantiates, ensuring proper rate limiting across all LLM calls.
    """

    def run(
        self,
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
        """Run algorithm and return results.

        Args:
            dataset: Dataset to run on
            algo_name: Algorithm name ("gpo", "opro", "textgrad")
            run_name: Name for this run
            llm: LLM family to use ("llama3.1", "qwen3", "gpt4.1")
            api_key: API key for LLM service
            verbosity: Logging verbosity (0=silent, 1=default, 2=detailed, 3=debug)
            batch_size: Batch size for training
            loss_batch_size: Batch size for loss computation
            gradient_batch_size: Batch size for gradient computation
            eval_every: Evaluate every N steps
        """
        print(
            f"[AlgorithmRunner] Starting {algo_name} on {dataset.dataset_name} (run: {run_name}, llm: {llm})"
        )

        try:
            tasks = dataset.tasks

            # Get configuration
            initial_prompt = get_initial_prompt(
                dataset_name=dataset.dataset_name, tasks=tasks
            )
            task_losses = get_task_losses(dataset_name=dataset.dataset_name)

            # Create shared LimitSet for all LLMs in this runner instance
            # All LLM workers will share these limits for efficient rate limiting
            shared_limits = LimitSet(
                limits=[
                    CallLimit(window_seconds=60, capacity=1_000),  # 1000 calls/min
                    RateLimit(
                        key="input_tokens",
                        window_seconds=60,
                        capacity=10_000_000,  # 10M input tokens/min
                    ),
                    RateLimit(
                        key="output_tokens",
                        window_seconds=60,
                        capacity=1_000_000,  # 1M output tokens/min
                    ),
                ],
                shared=True,  # Shared across all LLM workers
                mode="asyncio",  # Match LLM worker mode
            )

            # Create LLMs with shared limits
            task_llm = create_task_llm(llm=llm, api_key=api_key, limits=shared_limits)
            optimizer_llm = create_optimizer_llm(
                llm=llm, api_key=api_key, limits=shared_limits
            )
            gradient_llm = create_gradient_llm(
                llm=llm, api_key=api_key, limits=shared_limits
            )
            loss_llm = create_loss_llm(llm=llm, api_key=api_key, limits=shared_limits)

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
