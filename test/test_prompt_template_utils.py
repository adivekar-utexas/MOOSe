from prompt_moo.prompt_template_utils import PromptTemplate
from prompt_moo.tasks_utils import Task
from typing import List

if __name__ == "__main__":
    evaluation_skeleton = """
Evaluation Prompt for LLM Summary Quality

Evaluates a summary based on multiple criteria with 1–5 scoring.
  """

    uni_template = PromptTemplate.of(
        "single", skeleton=evaluation_skeleton, instruction="...", task="..."
    )

    print("Uni-objective Template:")
    print(uni_template.build())
    print(uni_template.to_str())

    # ---- Multi-objective ----
    tasks: List[Task] = [
        Task(task_name="Relevance", task_description="1–5, capturing all key points."),
        Task(
            task_name="Consistency", task_description="1–5, accuracy and factual truth."
        ),
        Task(
            task_name="Coherence", task_description="1–5, clarity and narrative flow."
        ),
        Task(task_name="Fluency", task_description="1–5, grammar and readability."),
    ]

    instructions = {
        "Relevance": "Focus on capturing all key points and essential information.",
        "Consistency": "Evaluate the factual correctness of the summary.",
        "Coherence": "Assess the logical flow and connectedness of sentences.",
        "Fluency": "Check grammar, clarity, and readability.",
    }

    multi_template = PromptTemplate.of(
        "multi", skeleton=evaluation_skeleton, tasks=tasks, instruction=instructions
    )

    print("\nMulti-objective Template:")
    print(multi_template.build())
    print(multi_template.to_str())
