import os, pytest
from typing import List, Dict, Any

from src.data_input import Dataset
from src.tasks_utils import Task
from src.prompt_template_utils import PromptTemplate
from src.llm_utils import LLM, PromptPrediction
from src.loss_fn_utils import LossFunction
from src.textual_loss_utils import TextualFeedback

@pytest.mark.integration
def test_textual_loss_pipeline():
  data_file_path = "../expt/summeval/cleaned_test_df.parquet"

  df = Dataset.of(
    "par",
    file_path=data_file_path,
    target_variables=["fluency", "coherence", "consistency", "relevance"],
    dependent_variables=["machine_summary", "text"]
  )

  samples = df.head(10)

  evaluation_skeleton = """
Evaluation Prompt for LLM Summary Quality

Evaluates a summary based on multiple criteria with 1–5 scoring.
Your output must be strictly a JSON format like this ->

{{
  "scores": {{
    "task1" : 1|2|3|4|5,
    "task2" : 1|2|3|4|5,
  }}
}}

Do NOT include any other component other than the JSON format, no explanation.
      """

  tasks = [
    Task(task_name="relevance", task_description="1–5, capturing all key points."),
    Task(task_name="consistency", task_description="1–5, accuracy and factual truth."),
    Task(task_name="coherence", task_description="1–5, clarity and narrative flow."),
    Task(task_name="fluency", task_description="1–5, grammar and readability.")
  ]

  instructions = {
    "relevance": "Focus on capturing all key points and essential information.",
    "consistency": "Evaluate the factual correctness of the summary.",
    "coherence": "Assess the logical flow and connectedness of sentences.",
    "fluency": "Check grammar, clarity, and readability."
  }

  prompt = PromptTemplate.of(
    "multi",
    skeleton=evaluation_skeleton,
    instruction=instructions,
    tasks=tasks,
  )

  api_key = os.getenv("OPENROUTER_API_KEY")
  llm = LLM.of(
    "openrouter",
    model_name="meta-llama/llama-3.1-8b-instruct",
    api_key=api_key,
    temperature=0.3,
    top_p=1.0
  )

  predictions: List[PromptPrediction] = []
  for i in range(20):
    input = df[i]
    prediction = PromptPrediction(prompt_template=prompt, input=input, llm=llm)
    predictions.append(prediction)

  # pred_sample = predictions[0].to_dict()
  # for k, v in pred_sample.items():
  #   print(f"{k}: {v}\n")

  reflection_skeleton = """
You are given a dictionary with their accuracy scores between 0 to 1 which were prompted on their said instruction that are mentioned below, your task is to reflect upon their performance on each metric.
Your reflection should be accurate to show whether the instruction underperformed for the said instruction or not. 
Just include your reflection in 2-3 sentences and do not include anything else.
  """

  task_flu = Task(task_name="fluency", task_description="1–5, grammar and readability.")
  task_coh = Task(task_name="coherence", task_description="1–5, clarity and narrative flow.")
  reflection_prompt_template = PromptTemplate.of(
    "single",
    skeleton=reflection_skeleton,
    instruction=instructions["fluency"],
    task=str(task_flu),
  )

  reflection_prompt_template_coh = PromptTemplate.of(
    "single",
    skeleton=reflection_skeleton,
    instruction=instructions["coherence"],
    task=str(task_coh),
  )

  flu_loss_fn = LossFunction(type='max', llm=llm, predictions=predictions,
                             reflection_prompt_template=reflection_prompt_template, task=task_flu, reflection=None)
  coh_loss_fn = LossFunction(type="max", llm=llm, predictions=predictions,
                             reflection_prompt_template=reflection_prompt_template_coh, task=task_coh)

  loss_fns : Dict[Task, LossFunction] = {
    task_flu: flu_loss_fn,
    task_coh: coh_loss_fn,
  }

  i = 0
  textual_feedbacks : List[TextualFeedback] = []

  for prediction in predictions:
    feedback = TextualFeedback.of(
      prompt_template=prompt,
      prediction=prediction,
      loss_fns=loss_fns,
    )

    assert isinstance(feedback, TextualFeedback)
    textual_feedbacks.append(feedback)

    print(f"==================== Sample {i + 1} ======================\n")
    i += 1
    print(f"Prediction -> {prediction.to_str()}")
    assert isinstance(prediction.to_str(), str)
    print(f"evals -> {feedback.get_scores()}")
    assert isinstance(feedback.get_scores(), dict)
    print(f"Reflections -> {feedback.get_reflections()}")
    assert isinstance(feedback.get_reflections(), dict)
    print("\n\n")

  assert textual_feedbacks is not None, f"Textual feedbacks cannot be None"

if __name__ == "__main__":
  test_textual_loss_pipeline()