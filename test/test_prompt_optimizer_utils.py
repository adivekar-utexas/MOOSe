import os, pytest
from typing import List, Dict, Any
from expt.dataset import SummEval
from prompt_moo.data_input import Dataset
from prompt_moo.llm_utils import PromptPrediction, LLM
from prompt_moo.loss_fn_utils import LossFunction
from prompt_moo.prompt_trajectory import PromptTrajectory
from prompt_moo.textual_loss_utils import TextualFeedback
from prompt_moo.textgrad_utils import TextGradsComputer, TextGradients
from prompt_moo.prompt_optimizer_utils import PromptOptimizer
from prompt_moo.prompt_template_utils import PromptTemplate, UniObjectivePromptTemplate
from prompt_moo.tasks_utils import Task


@pytest.mark.integration
def test_prompt_optimizer(openrouter_api_key):
    """Integration test for computing textual instruction gradients."""

    df_cls = Dataset.get_subclass("SummEval")
    train_df = df_cls.train("../expt/")

    prompt_predictions: List[PromptPrediction] = []

    for _, row in train_df.head(10).iterrows():
        input_dict: Dict[str, Dict[str, Any]] = {
            "input_cols": {col: row[col] for col in df_cls.input_cols if col in row},
            "gt_cols": {col: row[col] for col in df_cls.gt_cols if col in row},
        }
        prompt_predictions.append(PromptPrediction(input=input_dict))

    # Define evaluation skeleton and tasks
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

    tasks: List[Task] = [
        Task(
            task_name="fluency",
            task_description="1–5, grammar and readability.",
            task_instruction="Check grammar, clarity, and readability.",
        ),
        Task(
            task_name="coherence",
            task_description="1–5, clarity and narrative flow.",
            task_instruction="Assess the logical flow and connectedness of sentences.",
        ),
        Task(
            task_name="relevance",
            task_description="1–5, capturing all key points.",
            task_instruction="Focus on capturing all key points and essential information.",
        ),
        Task(
            task_name="consistency",
            task_description="1–5, accuracy and factual truth.",
            task_instruction="Evaluate the factual correctness of the summary.",
        ),
    ]

    instructions: Dict[str, str] = {
        task.task_name: task.task_instruction for task in tasks
    }

    task_prompt_template = PromptTemplate.of(
        "multi", skeleton=evaluation_skeleton, instruction=instructions, tasks=tasks
    )

    # Initialize LLM
    if openrouter_api_key is None:
        pytest.skip("OPENROUTER_API_KEY not found in _env file")

    llm = LLM.of(
        "openrouter",
        model_name="meta-llama/llama-3.1-8b-instruct",
        api_key=openrouter_api_key,
        temperature=0.3,
    )

    # Call LLM batch
    results: List[Dict[str, Any]] = llm.call_llm_batch(
        prompt_template=task_prompt_template,
        prompt_predictions=prompt_predictions,
        df=df_cls,
    )

    assert len(results) == 10, "LLM batch results length mismatch"

    reflection_skeleton = """
    You are given the evaluation results for a specific metric (Accuracy, Log Cross-Entropy Loss, or F1 Score) for a task, along with the model's output and the ground truth.

    Your job is to reflect on the model's performance for this metric and the instruction.

    - If the metric is **Accuracy** or **F1 Score**, higher values indicate better performance. 
    - If the metric is **Log Cross-Entropy Loss (LCE)**, lower values indicate better performance.
    - Reflection should consider whether the model's output matched the ground truth and what this indicates about the quality of the instruction.

    Write 2–3 sentences reflecting on this. 
    Do not explain what the metric is or use lists, bullet points, JSON, or special formatting — only plain sentences.
      """

    reflection_prompt_template_flu = PromptTemplate.of(
        "single",
        skeleton=reflection_skeleton,
        instruction=instructions["fluency"],
        task=str(tasks[0]),
    )

    reflection_prompt_template_rel = PromptTemplate.of(
        "single",
        skeleton=reflection_skeleton,
        instruction=instructions["relevance"],
        task=str(tasks[2]),
    )

    reflection_prompt_template_cons = PromptTemplate.of(
        "single",
        skeleton=reflection_skeleton,
        instruction=instructions["consistency"],
        task=str(tasks[3]),
    )

    # Define LossFunctions for selected tasks
    fluency_loss = LossFunction.of(
        "accuracy",
        llm=llm,
        type="max",
        task=tasks[0],
        reflection_prompt_template=reflection_prompt_template_flu,
    )
    consistency_loss = LossFunction.of(
        "lce",
        llm=llm,
        type="min",
        task=tasks[3],
        reflection_prompt_template=reflection_prompt_template_cons,
    )
    relevance_loss = LossFunction.of(
        "f1",
        llm=llm,
        type="max",
        task=tasks[2],
        reflection_prompt_template=reflection_prompt_template_rel,
    )

    # Compute metrics
    fluency_score = fluency_loss.compute_eval_metric(results)
    consistency_score = consistency_loss.compute_eval_metric(results)
    relevance_score = relevance_loss.compute_eval_metric(results)

    # Simple assertions to ensure metrics are within expected range
    assert 0.0 <= fluency_score <= 1.0, (
        f"Fluency accuracy out of range: {fluency_score}"
    )
    assert consistency_score >= 0.0, (
        f"Consistency LCE loss negative: {consistency_score}"
    )
    assert 0.0 <= relevance_score <= 1.0, (
        f"Relevance F1 out of range: {relevance_score}"
    )

    # Optionally print results for inspection
    print("\n=== Loss Function Scores ===")
    print(f"Fluency Accuracy: {fluency_score}")
    print(f"Consistency LCE Loss: {consistency_score}")
    print(f"Relevance F1 Score: {relevance_score}")

    loss_fns: Dict[Task, LossFunction] = {
        tasks[0]: fluency_loss,
        tasks[3]: consistency_loss,
        tasks[2]: relevance_loss,
    }

    textual_reflections: List[Dict[str, str]] = []
    for prediction in results:
        textual_feedback = TextualFeedback(
            task_prompt_template=task_prompt_template,
            prediction=prediction,
            loss_fns=loss_fns,
        )
        textual_reflections.append(textual_feedback.get_reflections())

    assert len(textual_reflections) == 10

    i = 1
    for reflection in textual_reflections:
        print(f"Sample {i}\n")
        print("\n".join(f"{k}: {v}" for k, v in reflection.items()))
        print("\n")
        i += 1

    gradient_skeleton: str = """
  You are given task-level reflections and scores for a prompt's performance across multiple tasks.
  Your job is to recommend **how to improve the instructions** for each task, given the issues reflected.

  A bad recommendation: 'Clarify the scoring criteria for grammar and readability, as the current instruction is vague.'
  A good recommendation: 'Simplify the instruction to explicitly ask the model to correct grammar, punctuation, and sentence clarity in a single pass.'

  Return ONLY a valid JSON object in this format:
  {
    "task_name_1": "Recommendation for improvement 1",
    "task_name_2": "Recommendation for improvement 2",
    ...
  }

  DO NOT add explanations or prose outside the JSON.
  """

    gradient_prompt_template = PromptTemplate.of(
        "multi", skeleton=gradient_skeleton, instruction=instructions, tasks=tasks
    )

    tg_computer = TextGradsComputer(llm=llm, prompt_template=gradient_prompt_template)

    scores: Dict[str, Dict[str, float]] = TextualFeedback(
        task_prompt_template=task_prompt_template,
        prediction=results[0],
        loss_fns=loss_fns,
    ).get_scores(results)

    assert scores is not None

    gradients = tg_computer.compute_gradients(
        scores=scores, reflections=textual_reflections
    )
    assert gradients is not None

    print(gradients)

    prompt_trajectory = PromptTrajectory(k=3, order="worst_to_best", metric_priority="accuracy")
    text_gradients = TextGradients(history=[], top_k=prompt_trajectory)

    text_gradients.push_element(
        text_grad_computer=tg_computer,
        scores=scores,
        loss_fns=loss_fns,
        reflections=textual_reflections,
    )

    history = text_gradients.get_history()
    assert len(history) == 1, "History should have one element after push_element"

    top_k_list = text_gradients.get_top_k_list()
    assert len(top_k_list) > 0, "Top-K list should not be empty"

    top_k_str = text_gradients.get_top_k_str()
    assert isinstance(top_k_str, str) and top_k_str, (
        "Top-K string representation should not be empty"
    )

    print("\n=== Computed Gradients ===")
    print(gradients)
    print("\n=== Top-K String ===")
    print(top_k_str)

    meta_prompt_instruction = f"""
Generate improved instructions in JSON format, based on the previous performances given below:

{text_gradients.get_top_k_str()}.

Use the exact task names from the list: {", ".join([t.task_name for t in tasks])}
{{
  "instructions" : {{
    "task1" : "improved instruction",
    "task2" : "improved instruction",
    ...
  }}
}}
"""
    meta_prompt_template = UniObjectivePromptTemplate(
        skeleton="You are a meta-optimizer. Given top-k previous instructions, generate improved ones. Only adhere to the output format given to you and do not contain anything else.",
        instruction=meta_prompt_instruction,
        task="meta-optimization",
    )

    optimizer = PromptOptimizer(
        meta_prompt_template=meta_prompt_template,
        llm=llm,
        skeleton=evaluation_skeleton,
    )

    updated_prompt = optimizer.optimize(text_grads=text_gradients, tasks=tasks)

    assert updated_prompt is not None
    print(updated_prompt.to_str())
