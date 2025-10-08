from lib.utils.prompt_template_utils import PromptTemplate
from lib.utils.tasks_utils import Task

if __name__ == "__main__":
  evaluation_skeleton = """
Evaluation Prompt for LLM Summary Quality

Evaluates a summary based on multiple criteria with 1–5 scoring.
  """


  uni_template = PromptTemplate.of(
    "single",
    skeleton=evaluation_skeleton,
    instruction="...", task="..."
  )

  print("Uni-objective Template:")
  print(uni_template.build())
  print(uni_template.to_str())


  # ---- Multi-objective ----
  tasks = [
    Task("Relevance", "1–5, capturing all key points."),
    Task("Consistency", "1–5, accuracy and factual truth."),
    Task("Coherence", "1–5, clarity and narrative flow."),
    Task("Fluency", "1–5, grammar and readability.")
  ]

  instructions = {
    "Relevance": "Focus on capturing all key points and essential information.",
    "Consistency": "Evaluate the factual correctness of the summary.",
    "Coherence": "Assess the logical flow and connectedness of sentences.",
    "Fluency": "Check grammar, clarity, and readability."
  }

  multi_template = PromptTemplate.of(
    "multi",
    skeleton=evaluation_skeleton,
    tasks=tasks,
    instruction=instructions
  )

  print("\nMulti-objective Template:")
  print(multi_template.build())
  print(multi_template.to_str())