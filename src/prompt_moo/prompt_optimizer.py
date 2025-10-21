"""
Prompt Optimizer: Transforms gradients into updated prompt.

This is Step 4 of the optimization pipeline.
"""

import json
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Union

from morphic import Registry, Typed

from src.prompt_moo.loss_computer import LossComputer
from src.prompt_moo.data_structures import Task, TextGradient, Batch, NumericFeedback, TextualFeedback
from src.prompt_moo.task_predictor import TaskPredictor
from src.prompt_moo.llm_workers import LLMWorkerPool
from src.prompt_moo.prompt_template_utils import PromptTemplate
from src.prompt_moo.prompt_trajectory import PromptTrajectory, TrajectoryElement

class PromptOptimizer(Typed, Registry, ABC):
    """Transforms gradients into updated prompt.

    This is a transformer component that generates new prompts from gradients.
    """

    _allow_subclass_override = True

    @abstractmethod
    def optimize(
        self,
        gradients: Dict[Union[str, Tuple[str, ...]], List[TextGradient]],
        current_prompt: PromptTemplate,
        tasks: List[Task],
        llm_pool: LLMWorkerPool,
        **kwargs,
    ) -> PromptTemplate:
        """Generate new prompt from gradients.

        Args:
            gradients: Dict of gradients from gradient computer
            current_prompt: Current prompt template
            tasks: List of tasks
            llm_pool: LLM pool for optimization
            **kwargs: Algorithm-specific context

        Returns:
            New PromptTemplate with updated instructions
        """
        pass


class LLMBasedOptimizer(PromptOptimizer):
    """Use LLM to generate improved prompt."""

    aliases = ["llm-based", "meta-prompt"]

    def optimize(
        self,
        gradients: Dict[Union[str, Tuple[str, ...]], List[TextGradient]],
        current_prompt: PromptTemplate,
        tasks: List[Task],
        llm_pool: LLMWorkerPool,
        **kwargs,
    ) -> PromptTemplate:
        """Generate new prompt using LLM meta-optimization.

        Args:
            gradients: Gradients from gradient computer
            current_prompt: Current prompt template
            tasks: List of tasks
            llm_pool: LLM pool for optimization
            **kwargs: Unused

        Returns:
            New PromptTemplate with updated instructions
        """
        # Build meta-prompt
        meta_prompt = self._build_meta_prompt(gradients, current_prompt, tasks)

        # Call optimizer LLM
        try:
            responses = llm_pool.call_batch([meta_prompt])
            response = responses[0] if len(responses) > 0 else "{}"

            # Parse response into new instructions
            new_instructions = self._parse_instructions(response, tasks)

            # Update tasks with new instructions
            updated_tasks = []
            for task in tasks:
                if task.task_name in new_instructions:
                    updated_tasks.append(
                        Task(
                            task_name=task.task_name,
                            task_description=task.task_description,
                            task_instruction=new_instructions[task.task_name],
                        )
                    )
                else:
                    updated_tasks.append(task)

            # Create new prompt template
            return PromptTemplate.of(
                "multi",
                skeleton=current_prompt.skeleton,
                instruction=new_instructions,
                tasks=updated_tasks,
            )
        except Exception:
            # On error, return current prompt unchanged
            return current_prompt

    def _build_meta_prompt(
        self,
        gradients: Dict[Union[str, Tuple[str, ...]], List[TextGradient]],
        current_prompt: PromptTemplate,
        tasks: List[Task],
    ) -> str:
        """Build meta-prompt for optimization.

        Args:
            gradients: Gradients to incorporate
            current_prompt: Current prompt template
            tasks: List of tasks

        Returns:
            Meta-prompt string
        """
        prompt = """You are a meta-optimizer that improves prompts based on feedback.

Current prompt instructions:
"""
        prompt += current_prompt.to_str()
        prompt += "\n\nImprovement suggestions:\n"

        for task_key, grad_list in gradients.items():
            task_name = task_key if isinstance(task_key, str) else ", ".join(task_key)
            prompt += f"\nFor task '{task_name}':\n"
            for grad in grad_list:
                prompt += f"- {grad.gradient_text}\n"

        task_names = [t.task_name for t in tasks]
        prompt += f"""
Based on these suggestions, generate improved instructions for each task.

Return ONLY a valid JSON object in this format:
{{
  "instructions": {{
    "{task_names[0] if len(task_names) > 0 else "task1"}": "improved instruction",
    ...
  }}
}}

Use these exact task names: {", ".join(task_names)}
"""
        return prompt

    def _parse_instructions(self, response: str, tasks: List[Task]) -> Dict[str, str]:
        """Parse instructions from LLM response.

        Args:
            response: Raw LLM response
            tasks: List of tasks

        Returns:
            Dict mapping task names to new instructions
        """
        # Extract JSON from response
        start = response.find("{")
        end = response.rfind("}") + 1

        if start == -1 or end == 0:
            # No JSON found, return current instructions
            return {t.task_name: t.task_instruction for t in tasks}

        json_str = response[start:end]
        try:
            parsed = json.loads(json_str)

            # Handle different response formats
            if "instructions" in parsed and isinstance(parsed["instructions"], dict):
                return parsed["instructions"]
            elif isinstance(parsed, dict):
                # Assume top-level keys are task names
                return parsed
            else:
                return {t.task_name: t.task_instruction for t in tasks}
        except json.JSONDecodeError:
            return {t.task_name: t.task_instruction for t in tasks}


class OPROOptimizer(PromptOptimizer):
    """OPRO-specific: Use top-k trajectory."""

    aliases = ["opro"]

    def optimize(
        self,
        gradients: Dict[Union[str, Tuple[str, ...]], List[TextGradient]],
        current_prompt: PromptTemplate,
        tasks: List[Task],
        llm_pool: LLMWorkerPool,
        trajectory: PromptTrajectory,
        **kwargs,
    ) -> PromptTemplate:
        """Generate new prompt using OPRO's top-k trajectory approach.

        Args:
            gradients: Gradients (used for scores in OPRO)
            current_prompt: Current prompt template
            tasks: List of tasks
            llm_pool: LLM pool for optimization
            **kwargs: Must contain 'trajectory' for top-k tracking

        Returns:
            New PromptTemplate with updated instructions
        """
        # Get trajectory from kwargs
        trajectory = kwargs.get("trajectory")

        # Build meta-prompt with top-k
        top_k_str = ""
        if trajectory is not None and len(trajectory) > 0:
            top_k_str = trajectory.get_top_k_str()

        task_names = [t.task_name for t in tasks]

        meta_prompt = f"""Generate improved instructions in JSON format, based on the previous performances:

{top_k_str}

Task names: {", ".join(task_names)}

Return ONLY a valid JSON object in this format:
{{
  "instructions": {{
    "{task_names[0] if len(task_names) > 0 else "task1"}": "improved instruction",
    ...
  }}
}}

DO NOT include any explanations or text outside the JSON.
"""

        try:
            responses = llm_pool.call_batch([meta_prompt])
            response = responses[0] if len(responses) > 0 else "{}"

            new_instructions = self._parse_json(response)

            # Ensure all tasks have instructions
            for task in tasks:
                if task.task_name not in new_instructions:
                    new_instructions[task.task_name] = task.task_instruction

            # Create updated tasks
            updated_tasks = [
                Task(
                    task_name=task.task_name,
                    task_description=task.task_description,
                    task_instruction=new_instructions.get(
                        task.task_name, task.task_instruction
                    ),
                )
                for task in tasks
            ]

            return PromptTemplate.of(
                "multi",
                skeleton=current_prompt.skeleton,
                instruction=new_instructions,
                tasks=updated_tasks,
            )
        except Exception:
            # On error, return current prompt
            return current_prompt

    def _parse_json(self, response: str) -> Dict[str, str]:
        """Parse JSON response from LLM.

        Args:
            response: Raw LLM response

        Returns:
            Dict of instructions
        """
        start = response.find("{")
        end = response.rfind("}") + 1

        if start == -1 or end == 0:
            return {}

        json_str = response[start:end]
        try:
            parsed = json.loads(json_str)
            if "instructions" in parsed and isinstance(parsed["instructions"], dict):
                return parsed["instructions"]
            elif isinstance(parsed, dict):
                return parsed
            else:
                return {}
        except json.JSONDecodeError:
            return {}

class GPOOptimizer(PromptOptimizer):
    """
    GPO-Specific Prompt Optimizer:
    1. Build meta-prompt using trajectory (top-k)
    2. Generate candidate prompts using LLM
    3. Evaluate each candidate
    4. Select best candidate and push to trajectory.
    """
    aliases = ["gpo"]

    def optimize(
        self,
        gradients: Dict[Union[str, Tuple[str, ...]], List[TextGradient]],
        current_prompt: PromptTemplate,
        tasks: List[Task],
        llm_pool: LLMWorkerPool,
        **kwargs,
    ) -> PromptTemplate:
        trajectory: PromptTrajectory = kwargs.get("trajectory")
        candidate_count: int = kwargs.get("candidate_count", 3)

        if trajectory is None:
            raise ValueError("[GPOOptimizer] Missing required 'trajectory' in kwargs")

        ## Build Meta Prompt
        top_k_elements = trajectory.get_topk()
        top_k_text = trajectory.get_top_k_str()
        gradient_text = self._format_gradients_for_meta_prompt(gradients)

        # Example structure of expected JSON
        # {
        #   "candidates": [
        #       {"instruction": {"task1": "...", "task2": "..."}},
        #       {"instruction": {"task1": "...", "task2": "..."}},
        #   ]
        # }

        # Build example instruction mapping dynamically
        example_instruction = ",\n".join(
            [
                f'        "{task.task_name}": "Rewrite the instruction for {task.task_name} here"'
                for task in tasks]
        )

        meta_prompt = f"""
You are an expert prompt engineer. You are optimizing a task prompt for multiple tasks.

Below is the **Top-{len(top_k_elements)} Trajectory** (past best prompts and their scores):
{top_k_text}

Below are the **Gradients / Improvement suggestions** from the last step:
{gradient_text}

Generate exactly {candidate_count} improved candidate prompts **as a single JSON dictionary only**. 
Do not include any text outside the JSON.

Each candidate must provide separate instructions for each task. Use the task's name as the key. 
For example, the JSON structure should be:

{{
  "candidates": [
    {{
      "instruction": {{
{example_instruction}
      }}
    }},
    ...
  ]
}}
        """.strip()

        ## Query LLM for candidate generation
        raw_response_list = llm_pool.call_batch([meta_prompt])
        raw_response = raw_response_list[0] if len(raw_response_list) else ""
        # print(raw_response)

        s = raw_response.find('{')
        e = raw_response.rfind('}') + 1

        if s == -1 or e == 0:
            print("[GPOOptimizer] No JSON object found in LLM output")
            print(f"Raw output:\n{raw_response}")
            candidates = []
        else:
            json_str = raw_response[s:e]
            try:
                response_json = json.loads(json_str)
                candidates = response_json.get("candidates", [])
            except json.JSONDecodeError as ex:
                print(f"[GPOOptimizer] Failed to parse JSON: {ex}")
                print(f"Extracted string:\n{json_str}")
                candidates = []

        ## Evaluate each candidate
        best_score = float("-inf")
        best_candidate_prompt = None
        best_feedbacks = None

        predictor = TaskPredictor.of("standard")
        loss_computer = LossComputer.of("gpo")

        batch : Batch = kwargs.get("batch")
        batch_size = len(batch.samples)
        loss_functions = kwargs.get("loss_functions", {})

        if batch is None:
            print("[GPOOptimizer] no batch is provided, skipping candidate evaluation.")
            return current_prompt

        for cand_idx, cand in enumerate(candidates):
            cand_instruction = cand.get("instruction")
            if not cand_instruction or not isinstance(cand_instruction, Dict):
                print(f"[GPOOptimizer] Candidate #{cand_idx} has no instruction, skipping")
                continue

            candidate_prompt = PromptTemplate.of(
                "multi",
                skeleton=current_prompt.skeleton,
                instruction=cand_instruction,
                tasks=tasks
            )

            predictions = predictor.predict(
                batch=batch,
                prompt_template=candidate_prompt,
                llm_pool=llm_pool,
            )

            feedbacks = loss_computer.compute(
                predictions=predictions,
                ground_truths=batch.samples,
                tasks=tasks,
                llm_pool=None,
                batch_size=batch_size,
                **{"loss_functions": loss_functions}
            )


            ## Compute total score (multi-task sum)
            scores_dict: Dict[str, Dict[str, float]] = {}

            for task_name, task_feedback_list in feedbacks.items():
                task_scores: Dict[str, float] = {}
                for idx, fb in enumerate(task_feedback_list):
                    if isinstance(fb, NumericFeedback):
                        # Use Optimization direction to determine sign
                        value = fb.value if fb.optimization_direction == "maximize" else -fb.value
                        metric_name = getattr(fb, "metric_name")
                        task_scores[metric_name] = value
                if task_scores:
                    scores_dict[task_name] = task_scores
            # print(f"Scores Dict: {scores_dict}\n")

            total_score = 0.0
            for task_name, task_scores in scores_dict.items():
                total_score += sum(task_scores.values())

            print(f"[GPOOprimizer] Candidate {cand_idx} score: {total_score}")
            if total_score > best_score:
                best_score = total_score
                best_candidate_prompt = candidate_prompt
                best_feedbacks = feedbacks

        if best_candidate_prompt is None:
            print(
                "[GPOOptimizer] No valid candidate evaluated, keeping current prompt")
            return current_prompt

        element = self._build_trajectory_element(
            best_candidate_prompt,
            best_feedbacks,
            gradients,
            tasks
        )
        trajectory.push(element)

        print(f"[GPOOptimizer] Selected best candidate with score: {best_score}")
        return best_candidate_prompt

    def _build_trajectory_element(
        self, prompt : PromptTemplate,
        feedbacks: Dict[
        Union[str, Tuple[str, ...]], List[Union[NumericFeedback, TextualFeedback]]],
        gradients : Dict[Union[str, Tuple[str, ...]], List[TextGradient]],
        tasks : List[Task],
    ) -> TrajectoryElement:
        """Build a TrajectoryElement from evaluated prompt."""
        scores = {}
        for task_key, fb_list in feedbacks.items():
            scores[task_key] = {}
            for fb in fb_list:
                if hasattr(fb, "metric_name") and hasattr(fb, "value"):
                    scores[task_key][fb.metric_name] = fb.value

        grads = {}
        for task_key, grad_list in gradients.items():
            grads[task_key] = " ".join(g.gradient_text for g in grad_list)

        return TrajectoryElement(
            loss_fns={},
            scores=scores,
            grads=grads,
            instructions=prompt.instruction,
        )

    def _format_gradients_for_meta_prompt(self, gradients: Dict[Union[str, Tuple[str, ...]], List[TextGradient]]) -> str:
        formatted = []
        for task, grad_list in gradients.items():
            gtext = " ".join(g.gradient_text for g in grad_list)
            formatted.append(f"Task {task}: {gtext}")
        return "\n".join(formatted)
