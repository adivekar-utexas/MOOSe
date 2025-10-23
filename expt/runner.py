import os
from typing import Any, Dict

from prompt_moo.algorithm import GPO, OPRO, TextGrad
from prompt_moo.data_input import Dataset
from prompt_moo.data_structures import Task
from prompt_moo.llm_workers import LLMWorkerPool
from prompt_moo.prompt_template_utils import PromptTemplate
from prompt_moo.task_predictor import parse_task_response


def parse_task_response_retry_until(response: str) -> dict:
    try:
        parse_task_response(response)
        return True
    except Exception:
        return False


def create_task_llm():
    return LLMWorkerPool(
        name="task_llm",
        worker_class="openrouter",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        model_name="meta-llama/llama-3.1-8b-instruct",
        temperature=0.1,
        max_workers=100,
        worker_mode="thread",
        retry_until=parse_task_response_retry_until,
        max_tokens=1000,
    )


def create_optimizer_llm():
    return LLMWorkerPool(
        name="optimizer_llm",
        worker_class="openrouter",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        model_name="meta-llama/llama-3.1-70b-instruct",
        temperature=1.0,
        max_workers=30,
        worker_mode="thread",
        retry_until=None,
        max_tokens=4096,
    )


def create_gradient_llm():
    return LLMWorkerPool(
        name="gradient_llm",
        worker_class="openrouter",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        model_name="meta-llama/llama-3.1-70b-instruct",
        temperature=0.1,
        max_workers=30,
        worker_mode="thread",
        retry_until=None,
        max_tokens=4096,
    )


def create_loss_llm():
    return LLMWorkerPool(
        name="loss_llm",
        worker_class="openrouter",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        model_name="meta-llama/llama-3.1-70b-instruct",
        temperature=0.1,
        max_workers=30,
        worker_mode="thread",
        retry_until=None,
        max_tokens=4096,
    )


def run_single_task(
    *,
    dataset_name: str,
    algo_name: str,
    task: Task,
    initial_prompt: PromptTemplate,
) -> Dict[str, Any]:
    dataset = Dataset.of(dataset_name, data_dir=".")

    tasks = [task]
    task_losses = {
        task.task_name: "accuracy",
    }

    task_llm = create_task_llm()
    optimizer_llm = create_optimizer_llm()
    gradient_llm = create_gradient_llm()
    loss_llm = create_loss_llm()

    # print(initial_prompt.to_str())
    if algo_name == "gpo":
        algo = GPO(
            task_llm=task_llm,
            gradient_llm=gradient_llm,
            optimizer_llm=optimizer_llm,
            loss_llm=loss_llm,
            tasks=tasks,
            steps=101,
            batch_size=int(os.getenv("BATCH_SIZE")),
            k=5,
            task_losses=task_losses,
            eval_every=int(os.getenv("EVAL_EVERY")),
            warmup_steps=5,
            loss_batch_size=int(os.getenv("LOSS_BATCH_SIZE")),
            gradient_batch_size=int(os.getenv("GRADIENT_BATCH_SIZE")),
            name=f"run1_{task.task_name}",
        )

    if algo_name == "textgrad":
        algo = TextGrad(
            task_llm=task_llm,
            gradient_llm=gradient_llm,
            optimizer_llm=optimizer_llm,
            loss_llm=loss_llm,
            tasks=tasks,
            steps=101,
            batch_size=int(os.getenv("BATCH_SIZE")),
            eval_every=int(os.getenv("EVAL_EVERY")),
            loss_batch_size=int(os.getenv("LOSS_BATCH_SIZE")),
            gradient_batch_size=int(os.getenv("GRADIENT_BATCH_SIZE")),
            name=f"run1_{task.task_name}",
        )

    if algo_name == "opro":
        algo = OPRO(
            task_llm=task_llm,
            optimizer_llm=optimizer_llm,
            tasks=tasks,
            steps=101,
            batch_size=int(os.getenv("BATCH_SIZE")),
            k=5,
            task_losses=task_losses,
            eval_every=int(os.getenv("EVAL_EVERY")),
            loss_batch_size=int(os.getenv("LOSS_BATCH_SIZE")),
            gradient_batch_size=int(os.getenv("GRADIENT_BATCH_SIZE")),
            name=f"run1_{task.task_name}",
        )

    results = algo.train(dataset=dataset, initial_prompt=initial_prompt)
    return results
