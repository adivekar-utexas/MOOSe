import pytest, os
from prompt_moo.data_input import Dataset
from prompt_moo.prompt_template_utils import PromptTemplate
from prompt_moo.tasks_utils import Task
from prompt_moo.llm_utils import LLM
from prompt_moo.algo import PromptAlgorithm
from typing import List, Dict, Optional


@pytest.mark.integration
def test_opro(openrouter_api_key):
    data_file_path = "../expt/summeval/cleaned_train_df.parquet"

    df = Dataset.of(
        "par",
        file_path=data_file_path,
        target_variables=["fluency", "coherence", "consistency", "relevance"],
        dependent_variables=["machine_summary", "text"],
    )

    evaluation_skeleton = """
Evaluation Prompt for LLM Summary Quality

Evaluates a summary based on multiple criteria with 1–5 scoring.
Your output must be strictly a JSON format like this ->

{
  "scores": {
    "task1" : 1|2|3|4|5,
    "task2" : 1|2|3|4|5
  }
}

Do NOT include any other component other than the JSON format, no explanation.
    """

    task_flu = Task(
        task_name="fluency",
        task_description="1–5, grammar and readability.",
        task_instruction="Check grammar, clarity, and readability.",
    )
    task_coh = Task(
        task_name="coherence",
        task_description="1–5, clarity and narrative flow.",
        task_instruction="Assess the logical flow and connectedness of sentences.",
    )
    task_rel = Task(
        task_name="relevance",
        task_description="1–5, capturing all key points.",
        task_instruction="Focus on capturing all key points and essential information.",
    )
    task_cons = Task(
        task_name="consistency",
        task_description="1–5, accuracy and factual truth.",
        task_instruction="Evaluate the factual correctness of the summary.",
    )

    tasks = [task_flu, task_coh, task_rel, task_cons]
    instructions = {task.task_name: task.task_instruction for task in tasks}

    if openrouter_api_key is None:
        pytest.skip("OPENROUTER_API_KEY not found in _env file")
    
    task_llm = LLM.of(
        "openrouter",
        model_name="meta-llama/llama-3.1-8b-instruct",
        api_key=openrouter_api_key,
        temperature=0.2,
    )

    optim_llm = LLM.of(
        "openrouter",
        model_name="meta-llama/llama-3.1-8b-instruct",
        api_key=openrouter_api_key,
        temperature=0.2,
    )

    task_losses = {
        "fluency": "accuracy",
        "coherence": "accuracy",
        "relevance": "accuracy",
        "consistency": "accuracy",
    }

    opro = PromptAlgorithm.of(
        "OPRO",
        task_llm=task_llm,
        optim_llm=optim_llm,
        epochs=5,
        k=3,
        epochs_per_eval=2,
        task_losses=task_losses,
    )

    initial_prompt: PromptTemplate = PromptTemplate.of(
        "multi",
        tasks=tasks,
        instruction=instructions,
        skeleton=evaluation_skeleton,
    )

    res = opro.train(df=df, initial_prompt=initial_prompt)
    # print(res["top-k"])
    # print(res["history"])
    print(res["best-prompt"].to_str())


if __name__ == "__main__":
    test_opro()
