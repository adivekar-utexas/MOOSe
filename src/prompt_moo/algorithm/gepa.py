"""
GEPA (Genetic-Pareto) prompt optimization scaffold (SummEval context).

This module contains:
- GEPANode: prompt candidate + ancestry pointers + stored per-sample objective scores
- GEPASearchTree: genealogy container (stores *all* admitted nodes)
- GEPAParetoFrontier: non-dominated archive + sampling distribution (default: accuracy-based)
- GEPAMutator: hook-based mutation operator 
  outside this file; this file only defines the interface points to plug that pipeline in)
- GEPA: main optimization loop (mutation-only; merge/crossover intentionally NOT implemented)

Design constraints:
- Each node stores predictions_scores shaped (n_samples, n_objectives). (n_objectives = 4 for SummEval)
- Pareto dominance comparison is done on a *metric vector* of length n_objectives, where
  objective j uses metric_classes[j] (accuracy/f1/mae, etc.). Comparisons are done in
  normalized space (Metric.normalized_score), so "higher is always better".
- Frontier sampling uses a separate notion of "correctness" (default: accuracy at sample-level).
"""

from __future__ import annotations
import os

from typing import Any, Callable, Dict, List, Optional, Tuple, Union, Set

import numpy as np
import pandas as pd
from morphic import Typed, validate
from morphic.typed import format_exception_msg

from pydantic import Field, PrivateAttr
from concurry import ProgressBar

from ..config import promptmoo_config

from ..gradient_computer import GradientComputer
from ..instruction_schema import carry_instruction_criteria
from ..llm_utils import apply_prompt_suffix
from ..loss_computer import LossComputer
from ..metrics import Metric
from ..observability import ObservabilityManager
from ..prompt_algorithm import PromptAlgorithm, _derive_task_predictor
from ..task_output_spec import TaskOutputSpec
from ..task_predictor import is_decision_model_pool
from ..prompt_optimizer import PromptOptimizer
from ..prompt_template import PromptTemplate
from ..prompt_trajectory import PromptTrajectory
from datetime import datetime
# (add to existing imports)
from ..data_input import Dataset
from ..task_predictor import TaskPredictor
from ..types import (
    COMBINE_ALL_TASKS,
    SEPARATE_TASKS,
    GepaTaskStrategy,
    extract_instructions_json,
    strip_smart_quotes,
)
from ..data_structures import (
    Batch, 
	DatasetSample, 
	PredictionResult, 
	Task, TaskInstruction, OptimizerResult, 
	NumericFeedback, 
	TextualFeedback, 
	TextGradient
)

GEPA_BACKWARD_SYSTEM_PROMPT: str = (
    "You are part of the GEPA mutation pipeline. You are the gradient (feedback) engine. "
    "Your only responsibility is to give intelligent, creative, and constructive feedback "
    "to text variables, given an objective specified in <OBJECTIVE_FUNCTION> </OBJECTIVE_FUNCTION> tags. "
    "The variables may be prompts, task instructions, code, or other text used inside a larger system.\n"
    "Pay close attention to the role description of the variable (<ROLE>) and the context in which it is used "
    "(<LM_SYSTEM_PROMPT>, <LM_INPUT>, <LM_OUTPUT>). Assume the variable will be used in a similar context in the future.\n"
    "Only provide strategies, explanations, and methods to change the variable. "
    "DO NOT propose a rewritten version of the variable; producing the new variable is the optimizer's job. "
    "Your job is to send feedback/criticism (compute 'gradients') that helps the optimizer improve downstream performance.\n"
    "Examples of good feedback include: "
    "'Since language models have the X failure mode...', "
    "'Adding constraint X can fix this error because...', "
    "'Removing instruction Y can improve the objective because...', "
    "'Changing requirement X to Y would fix the mistake because...'.\n"
    "If the variable is already working well (objective is satisfied / outputs are accurate), describe what aspects are working "
    "and why they lead to correct results. Positive feedback is essential so the optimizer knows what to preserve.\n\n"
    "### Glossary of tags that will be sent to you:\n"
    "# - <LM_SYSTEM_PROMPT>: The system prompt for the language model.\n"
    "# - <LM_INPUT>: The input to the language model.\n"
    "# - <LM_OUTPUT>: The output of the language model.\n"
    "# - <OBJECTIVE_FUNCTION>: The objective of the optimization task.\n"
    "# - <VARIABLE>: Specifies the span of the variable.\n"
    "# - <ROLE>: The role description of the variable."
)


# ---------------------------------------------------------------------
# Core data structures
# ---------------------------------------------------------------------


class GEPANode(Typed):
	"""
	GEPANode is an immutable container for one prompt variant in the GEPA search tree, storing the PromptTemplate, 
	its evaluated per-sample objective scores, and ancestry pointers needed to trace genealogy across mutation steps.

	Purpose
	-------
	- Persist a prompt candidate together with its evaluated objective scores.
	- Store ancestry pointers for lineage analysis and future crossover operators.

	Parameters
	----------
	node_id:
		Unique identifier within the tree.
	prompt_template:
		The full prompt (skeleton + instruction) for this candidate.
	depth:
		Depth in the tree (root=0).
	metadata:
		Optional arbitrary key-value data (e.g., step, seed, debug artifacts).

	Specifics
	---------
	- `predictions` is stored as a fixed matrix with shape (n_samples, n_objectives),
	  where each column corresponds to a GT objective (SummEval: 4 gt columns).
	- `_parent` and `_children` define the genealogy edges for this node.

	Private attrs
	------------
	_predictions:
		Per-sample objective scores (n_samples, n_objectives).
	_children, _parent:
		Ancestry pointers for genealogy (sufficient for later LCA / merge work).
	"""

	node_id: int
	prompt_template: PromptTemplate
	depth: int = 0
	metadata: Dict[str, Any] = Field(default_factory=dict)

	_predictions: np.ndarray = PrivateAttr()
	_children: List["GEPANode"] = PrivateAttr(default_factory=list)
	_parent: Optional["GEPANode"] = PrivateAttr(default=None)

	@classmethod
	def pre_initialize(cls, data: dict) -> None:
		predictions = data.pop("predictions", None)
		if predictions is None:
			raise ValueError("GEPANode requires 'predictions' (n_samples, n_objectives).")
		if not isinstance(predictions, np.ndarray):
			predictions = np.asarray(predictions, dtype=np.float64)
		if predictions.ndim != 2:
			raise ValueError(
				f"GEPANode predictions must be 2D (n_samples, n_objectives); got {predictions.shape}"
			)
		data["_predictions"] = predictions

		parent = data.pop("parent", None)
		if parent is not None:
			data["_parent"] = parent
			data["depth"] = parent.depth + 1
		else:
			data["_parent"] = None
			data.setdefault("depth", 0)

	@property
	def predictions(self) -> np.ndarray:
		return self._predictions

	@property
	def children(self) -> List["GEPANode"]:
		return list(self._children)

	@property
	def parent(self) -> Optional["GEPANode"]:
		return self._parent

	@property
	def n_validation_samples(self) -> int:
		return int(self._predictions.shape[0])

	@property
	def n_objectives(self) -> int:
		return int(self._predictions.shape[1])

	def add_child(self, node: "GEPANode") -> None:
		self._children.append(node)

	def remove_child(self, node: "GEPANode") -> None:
		self._children = [c for c in self._children if c is not node]

	def __repr__(self) -> str:
		return (
			f"GEPANode(id={self.node_id}, depth={self.depth}, "
			f"n_children={len(self._children)})"
		)


class GEPAParetoFrontier(Typed):
	"""
	GEPAParetoFrontier tracks the current non-dominated prompt set in GEPA, separate from the full genealogy. 
	It updates membership by Pareto dominance and provides a weighted sampler to choose parents for mutation.

	Purpose
	-------
	- Maintain the current Pareto-optimal set (non-dominated prompts).
	- Provide a sampler for selecting parent prompts for mutation steps.

	Parameters
	----------
	correct_fn:
		Callable used ONLY for sampling weights (not dominance). It must return a
		boolean mask of shape (n_samples,) indicating which eval samples are “correct”.

	Sampling
	--------
	- Sampling probability is proportional to each node's win count.
	- Win count is computed as sum(correct_fn(predictions, ground_truth)).

	Notes
	-----
	- Frontier membership is decided by dominance of normalized metric vectors
	  (length = n_objectives), while sampling uses per-sample correctness.
	"""

	correct_fn: Callable[..., np.ndarray]

	_nodes: List[GEPANode] = PrivateAttr(default_factory=list)
	_win_counts: Dict[int, int] = PrivateAttr(default_factory=dict)

	@property
	def nodes(self) -> List[GEPANode]:
		return list(self._nodes)

	def size(self) -> int:
		return len(self._nodes)

	def win_count(self, node: GEPANode) -> int:
		return int(self._win_counts.get(node.node_id, 0))

	def update_with_candidate(
		self,
		*,
		candidate: GEPANode,
		candidate_vec: np.ndarray,
		existing_vecs: Dict[int, np.ndarray],
		ground_truth: np.ndarray,
	) -> bool:
		"""
		Update the frontier after the search tree admits a new candidate node.

		High-level behavior
		-------------------
		- Reject if any existing frontier node strictly dominates the candidate.
		- Otherwise, add the candidate and evict any frontier nodes it dominates.
		- Recompute candidate win count using `correct_fn` for sampling.

		Args
		----
		candidate:
			New node admitted to the search tree.
		candidate_vec:
			Normalized objective vector for candidate (higher is better).
		existing_vecs:
			Mapping node_id -> normalized objective vector for all current frontier nodes.
		ground_truth:
			Universal eval ground-truth matrix used only for win-count computation.

		Returns
		-------
		bool
			True if the candidate is added to the frontier; False if dominated.
		"""
		# Reject if candidate is dominated by any current frontier node
		for n in self._nodes:
			vec = existing_vecs[n.node_id]
			if bool(np.all(vec >= candidate_vec) and np.any(vec > candidate_vec)):
				return False

		# Remove frontier nodes dominated by candidate
		survivors: List[GEPANode] = []
		for n in self._nodes:
			vec = existing_vecs[n.node_id]
			dominated_by_candidate = bool(np.all(candidate_vec >= vec) and np.any(candidate_vec > vec))
			if not dominated_by_candidate:
				survivors.append(n)
			else:
				self._win_counts.pop(n.node_id, None)
		self._nodes = survivors

		# Add candidate
		self._nodes.append(candidate)

		# Sampling weight (win count)
		correct_mask = self.correct_fn(predictions=candidate.predictions, ground_truth=ground_truth)
		if not isinstance(correct_mask, np.ndarray):
			correct_mask = np.asarray(correct_mask)
		if correct_mask.ndim != 1:
			raise ValueError("correct_fn must return shape (n_samples,) boolean mask.")
		self._win_counts[candidate.node_id] = int(np.sum(correct_mask))

		return True

	def sample(self) -> Optional[GEPANode]:
		"""
		Sample a frontier node proportional to its win count.

		High-level behavior
		-------------------
		- Convert win counts to a probability distribution.
		- Draw one node with probability proportional to its win count.
		- Fall back deterministically if all win counts are zero.

		Returns
		-------
		Optional[GEPANode]
			A sampled node, or None if the frontier is empty.
		"""
		if not self._nodes:
			return None

		weights = np.array([self.win_count(n) for n in self._nodes], dtype=np.float64)
		total = float(weights.sum())

		# Fallback: uniform-ish first element if all weights are zero
		if total <= 0:
			return self._nodes[0]

		probs = weights / total
		rng = np.random.default_rng()
		idx = int(rng.choice(len(self._nodes), p=probs))
		return self._nodes[idx]


class GEPASearchTree(Typed):
	"""
	GEPASearchTree stores the full genealogy of admitted prompt variants and provides Pareto-based admission. 
	It can also update an attached Pareto frontier so sampling is performed only over the current non-dominated set.

	Purpose
	-------
	- Maintain the complete history of prompt variants and their lineage links.
	- Provide a single admission gate based on Pareto dominance.
	- Cache normalized objective vectors per node for fast comparisons.

	Parameters
	----------
	metric_classes:
		List of Metric subclasses, one per objective (SummEval: 4 objectives).
	ground_truth (private):
		Universal eval ground-truth matrix shared by all prompts. Set at init via
		ground_truth=... or later via set_ground_truth(...).

	Specifics
	---------
	- Dominance is computed in normalized space (Metric.normalized_score), so higher
	  is always better across all objectives regardless of optimize direction.
	"""

	metric_classes: List[type[Metric]]

	_ground_truth: Optional[np.ndarray] = PrivateAttr(default=None)
	_nodes: List[GEPANode] = PrivateAttr(default_factory=list)
	_root: Optional[GEPANode] = PrivateAttr(default=None)
	_next_id: int = PrivateAttr(default=0)
	_frontier: Optional[GEPAParetoFrontier] = PrivateAttr(default=None)

	# Optional cache: node_id -> normalized metric vector (length n_objectives)
	_metric_vec_cache: Dict[int, np.ndarray] = PrivateAttr(default_factory=dict)

	@classmethod
	def pre_initialize(cls, data: dict) -> None:
		ground_truth = data.pop("ground_truth", None)
		if ground_truth is not None:
			if not isinstance(ground_truth, np.ndarray):
				ground_truth = np.asarray(ground_truth, dtype=np.float64)
			data["_ground_truth"] = ground_truth

		metric_classes = data.get("metric_classes")
		if metric_classes is None or len(metric_classes) == 0:
			raise ValueError("metric_classes must be a non-empty list of Metric subclasses")

	@property
	def root(self) -> Optional[GEPANode]:
		return self._root

	@property
	def nodes(self) -> List[GEPANode]:
		return list(self._nodes)

	@property
	def size(self) -> int:
		return len(self._nodes)

	def set_ground_truth(self, ground_truth: np.ndarray) -> None:
		if not isinstance(ground_truth, np.ndarray):
			ground_truth = np.asarray(ground_truth, dtype=np.float64)
		self._ground_truth = ground_truth

	def attach_frontier(self, frontier: GEPAParetoFrontier) -> None:
		self._frontier = frontier

	def add_root(
		self,
		prompt_template: PromptTemplate,
		predictions: np.ndarray,
		metadata: Optional[Dict[str, Any]] = None,
	) -> GEPANode:
		if self._root is not None:
			raise ValueError("Root node already exists")

		node = GEPANode(
			node_id=self._next_id,
			prompt_template=prompt_template,
			predictions=predictions,
			parent=None,
			metadata=metadata,
		)
		self._next_id += 1

		self._root = node
		self._nodes.append(node)
		self._metric_vec_cache[node.node_id] = self._compute_normalized_metric_vector(node.predictions)

		# If frontier is attached, add root to frontier too (typical usage).
		if self._frontier is not None:
			if self._ground_truth is None:
				raise ValueError("ground_truth must be set before updating Pareto frontier")
			existing_vecs: Dict[int, np.ndarray] = {
				n.node_id: self._metric_vec_cache[n.node_id] for n in self._frontier.nodes
			}
			self._frontier.update_with_candidate(
				candidate=node,
				candidate_vec=self._metric_vec_cache[node.node_id],
				existing_vecs=existing_vecs,
				ground_truth=self._ground_truth,
			)

		return node

	@validate
	def try_add_candidate(
		self,
		*,
		prompt_template: PromptTemplate,
		predictions: np.ndarray,
		parent: Optional[GEPANode] = None,
		metadata: Optional[Dict[str, Any]] = None,
		compare_against: str = "frontier",
	) -> Optional[GEPANode]:
		"""
		Attempt to admit a candidate node into the tree (and optionally the frontier).

		High-level behavior
		-------------------
		- Compute candidate's normalized objective vector from `predictions`.
		- Reject if dominated by the comparison set (frontier or all nodes).
		- If admitted, link genealogy, cache vectors, and update frontier.

		Args
		----
		prompt_template:
			Candidate PromptTemplate.
		predictions:
			Per-sample objective scores on the universal eval samples (n_samples, n_objectives).
		parent:
			Optional parent node for genealogy.
		metadata:
			Optional bookkeeping attached to the node.
		compare_against:
			"frontier" to compare only against current frontier nodes (recommended),
			or "all" to compare against every historical node in the tree.

		Returns
		-------
		Optional[GEPANode]
			The admitted node, or None if rejected by dominance.
		"""
		if parent is not None and parent not in self._nodes:
			raise ValueError("Parent node is not in this tree")

		cand_vec = self._compute_normalized_metric_vector(predictions)

		if compare_against not in ("frontier", "all"):
			raise ValueError("compare_against must be 'frontier' or 'all'")

		if compare_against == "frontier" and self._frontier is not None:
			for existing in self._frontier.nodes:
				ex_vec = self._metric_vec_cache.get(existing.node_id)
				if ex_vec is None:
					ex_vec = self._compute_normalized_metric_vector(existing.predictions)
					self._metric_vec_cache[existing.node_id] = ex_vec
				if self._dominates(ex_vec, cand_vec):
					return None
		else:
			for existing in self._nodes:
				ex_vec = self._metric_vec_cache.get(existing.node_id)
				if ex_vec is None:
					ex_vec = self._compute_normalized_metric_vector(existing.predictions)
					self._metric_vec_cache[existing.node_id] = ex_vec
				if self._dominates(ex_vec, cand_vec):
					return None

		node = GEPANode(
			node_id=self._next_id,
			prompt_template=prompt_template,
			predictions=predictions,
			parent=parent,
			metadata=metadata,
		)
		self._next_id += 1
		self._nodes.append(node)
		if parent is not None:
			parent.add_child(node)

		self._metric_vec_cache[node.node_id] = cand_vec

		# Update frontier if present
		if self._frontier is not None:
			if self._ground_truth is None:
				raise ValueError("ground_truth must be set before updating Pareto frontier")
			existing_vecs: Dict[int, np.ndarray] = {
				n.node_id: self._metric_vec_cache[n.node_id] for n in self._frontier.nodes
			}
			self._frontier.update_with_candidate(
				candidate=node,
				candidate_vec=cand_vec,
				existing_vecs=existing_vecs,
				ground_truth=self._ground_truth,
			)

		return node

	@validate
	def metric_vector(self, node: GEPANode) -> np.ndarray:
		vec = self._metric_vec_cache.get(node.node_id)
		if vec is None:
			vec = self._compute_normalized_metric_vector(node.predictions)
			self._metric_vec_cache[node.node_id] = vec
		return vec

	@validate
	def all_metric_vectors(self) -> np.ndarray:
		if not self._nodes:
			return np.zeros((0, len(self.metric_classes)), dtype=np.float64)
		return np.stack([self.metric_vector(n) for n in self._nodes])

	# -----------------------
	# Internals
	# -----------------------

	def _dominates(self, a: np.ndarray, b: np.ndarray) -> bool:
		"""
		Check strict Pareto domination in normalized space (higher is better).

		High-level behavior
		-------------------
		- a dominates b if a >= b on all objectives and a > b on at least one.
		- Vectors must already be normalized so that higher is always better.

		Args
		----
		a, b:
			Normalized objective vectors.

		Returns
		-------
		bool
			True if a strictly dominates b.
		"""
		return bool(np.all(a >= b) and np.any(a > b))

	def _compute_normalized_metric_vector(self, predictions: np.ndarray) -> np.ndarray:
		"""
		Compute normalized per-objective metric vector from predictions.

		High-level behavior
		-------------------
		- Compute a scalar metric per objective using Metric.compute(y_true, y_pred).
		- Convert each scalar metric to normalized space via Metric.normalized_score.
		- Return a vector (n_objectives,) where higher is always better.

		Expected shapes:
		- predictions: (n_samples, n_objectives)
		- ground_truth: (n_samples, n_objectives)

		Important assumption (SummEval / universal eval set):
		- The eval dataset is universal: every prompt is tracked on the same eval samples.
		- Therefore, ground_truth is a single fixed matrix shared by all nodes.
		  (Set once via `ground_truth` init arg or `set_ground_truth()`.)
		"""
		if not isinstance(predictions, np.ndarray):
			predictions = np.asarray(predictions, dtype=np.float64)
		if predictions.ndim != 2:
			raise ValueError(f"predictions must be 2D; got shape={predictions.shape}")

		n_objectives = int(predictions.shape[1])
		if len(self.metric_classes) != n_objectives:
			raise ValueError(
				f"metric_classes length {len(self.metric_classes)} != n_objectives {n_objectives}"
			)

		if self._ground_truth is None:
			raise ValueError("ground_truth must be set to compute metric vectors via Metric.compute()")

		gt = self._ground_truth
		if not isinstance(gt, np.ndarray):
			gt = np.asarray(gt, dtype=np.float64)
		if gt.shape != predictions.shape:
			raise ValueError(f"ground_truth shape {gt.shape} must match predictions shape {predictions.shape}")

		norm_scores: List[float] = []
		for j, metric_cls in enumerate(self.metric_classes):
			value = metric_cls.compute(
				y_true=list(gt[:, j]),
				y_pred=list(predictions[:, j]),
			)
			metric_obj = metric_cls(value=value)
			norm_scores.append(float(metric_obj.normalized_score))

		return np.asarray(norm_scores, dtype=np.float64)


# ---------------------------------------------------------------------
# Mutation-only GEPA loop
# ---------------------------------------------------------------------
class GEPAMutator(Typed):
	"""
	GEPAMutator runs one mutation operator step for GEPA. 
	It predicts task outputs on a training minibatch, generates loss feedback, computes textual gradients, and optimizes the prompt to yield a new candidate.

	Purpose
	-------
	
	- Keep the mutation pipeline consistent across GEPA experiments and modes.

	Parameters
	----------
	task_predictor:
		Produces List[PredictionResult] for a Batch and PromptTemplate.
	loss_computer:
		Computes Dict[Task, List[NumericFeedback|TextualFeedback]] from predictions and GTs.
	gradient_computer:
		Computes Dict[Task, List[TextGradient]] from feedbacks plus forward-pass context.
	prompt_optimizer:
		Produces OptimizerResult(new_prompt=...) from gradients and current prompt.
	llm_pool:
		LLM pool used by all operators above.
	tasks:
		List[Task] objects (SummEval: 4 tasks/gt columns).

	Specifics
	---------
	- This class is used only for mutation. Crossover/merging is intentionally absent.
	- The universal eval scoring is performed outside, by GEPA.evaluate_fn.
	"""

	# --- Required pipeline components (existing PromptMOO interfaces) ---
	# No default: pre_initialize derives it from the task model when omitted.
	task_predictor: Dict[str, Any]
	loss_computer: Dict[str, Any]
	gradient_computer: Dict[str, Any]
	prompt_optimizer: Dict[str, Any]
	
	task_llm: Any
	loss_llm: Optional[Any] = None
	gradient_llm: Optional[Any] = None
	optimizer_llm: Any

	# --- Config / context ---
	tasks: List[Task]
	verbosity: int = 1

	# Mirrors the TextGrad algorithm's minibatch design. GEPA can choose different
	# batch sizes, but the TextGrad-style per-instance backward pass expects these
	# to be 1 for strict faithfulness to the paper.
	loss_batch_size: int = 1
	gradient_batch_size: int = 1

	# Task strategy knobs are passed through to the underlying components (same naming
	# conventions as your textgrad.py).
	loss_task_strategy: GepaTaskStrategy = GepaTaskStrategy.SEPARATE_TASKS
	gradient_task_strategy: GepaTaskStrategy = GepaTaskStrategy.SEPARATE_TASKS
	optimizer_task_strategy: GepaTaskStrategy = GepaTaskStrategy.COMBINE_ALL_TASKS

	# Optional loss function config (per-task metric selection, etc.)
	loss_functions: Optional[Dict[str, Dict[str, Any]]] = None

	@classmethod
	def pre_initialize(cls, data: dict) -> None:
		"""Derive task_predictor from the task model; reject a decision task model as loss LLM.

		``mutate`` falls back to ``task_llm`` for textual loss feedback when
		``loss_llm`` is unset. A decision model cannot produce text, so that
		fallback must fail at construction rather than mid-run.
		"""
		_derive_task_predictor(data)
		if data["loss_llm"] is None and is_decision_model_pool(data["task_llm"]):
			raise ValueError(
				f"GEPAMutator: task_llm is a decision model "
				f"({vars(data['task_llm'])['_promptmoo_model_config']['name']!r}) and loss_llm is unset, "
				f"so loss feedback would fall back to the task model. Decision models cannot write "
				f"textual feedback; pass a text loss_llm."
			)

	@validate
	def mutate(
		self,
		*,
		parent_prompt: PromptTemplate,
		train_batch: Batch,
		task_output_specs: Dict[str, TaskOutputSpec],
	) -> Tuple[PromptTemplate, Dict[str, Any]]:
		"""
		Run a single mutation step starting from `parent_prompt` on `train_batch`.

		High-level behavior
		-------------------
		- Predict on the training batch (TaskPredictor).
		- Compute loss feedback then gradients (LossComputer → GradientComputer).
		- Optimize prompt using gradients (PromptOptimizer) to produce a new prompt.

		Args
		----
		parent_prompt:
			The parent PromptTemplate sampled from the frontier.
		train_batch:
			The training Batch used to compute predictions and feedback/gradients.

		Returns
		-------
		(PromptTemplate, metadata)
			- PromptTemplate: the new candidate prompt produced by the optimizer
			- metadata: debug info (predictions + feedback/gradient counts, etc.)
		"""
		predictor = TaskPredictor.of(self.task_predictor["name"])
		loss_comp = LossComputer.of(self.loss_computer["name"])
		grad_comp = GradientComputer.of(self.gradient_computer["name"])
		optimizer = PromptOptimizer.of(self.prompt_optimizer["name"])

		loss_llm = self.loss_llm if self.loss_llm is not None else self.task_llm
		grad_llm = self.gradient_llm if self.gradient_llm is not None else self.optimizer_llm
		input_col_labels = getattr(parent_prompt, "input_col_labels", None)

		# Step 1) Predict on the training batch.
		predictions: List[PredictionResult] = predictor.predict(
			train_batch, parent_prompt, self.task_llm, verbosity=self.verbosity,
			task_output_specs=task_output_specs,
			input_col_labels=parent_prompt.input_col_labels,
		)
		ground_truths: List[DatasetSample] = train_batch.samples

		# Step 2) Loss feedback.
		feedbacks = loss_comp.compute(
			predictions=predictions,
			ground_truths=ground_truths,
			tasks=self.tasks,
			prompt_template=parent_prompt,
			llm_pool=loss_llm,
			loss_batch_size=self.loss_batch_size,
			verbosity=self.verbosity,
			loss_functions=self.loss_functions,
			input_col_labels=input_col_labels,
			loss_task_strategy=self.loss_task_strategy,
        )

		# Step 3) Textual gradients.
		gradients = grad_comp.compute(
			feedbacks=feedbacks,
			prompt_template=parent_prompt,
			tasks=self.tasks,
			llm_pool=grad_llm,
			gradient_batch_size=self.gradient_batch_size,
			verbosity=self.verbosity,
			use_textual_feedback=True,
			predictions=predictions,
			ground_truths=ground_truths,
			input_col_labels=input_col_labels,
			gradient_task_strategy=self.gradient_task_strategy,
		)

		# Step 4) Optimize -> new candidate prompt.
		optimizer_result: OptimizerResult = optimizer.optimize(
			gradients=gradients,
			current_prompt=parent_prompt,
			tasks=self.tasks,
			llm_pool=self.optimizer_llm,
			verbosity=self.verbosity,
			batch=train_batch,
			predictions=predictions,
			ground_truths=ground_truths,
			input_col_labels=input_col_labels,
			optimizer_task_strategy=self.optimizer_task_strategy,
        )
		
		meta: Dict[str, Any] = {
            "n_train_samples": len(train_batch.samples),
            "loss_task_strategy": self.loss_task_strategy,
            "gradient_task_strategy": self.gradient_task_strategy,
            "optimizer_task_strategy": self.optimizer_task_strategy,
            "n_predictions": len(predictions),
            "n_feedback_items": int(sum(len(v) for v in feedbacks.values())),
            "n_gradients": int(sum(len(v) for v in gradients.values())),
        }
		return optimizer_result.new_prompt, meta

class GEPA(PromptAlgorithm):
	"""
	GEPA orchestrates the mutation-only Genetic-Pareto loop over a universal eval set. 
	It samples from the Pareto frontier, mutates prompts, evaluates candidates on fixed eval samples,
	and admits non-dominated prompts into the search tree.

	Purpose
	-------
	- Coordinate sampling, mutation, evaluation, and Pareto admission.
	- Ensure dominance comparisons are stable by using a universal eval set.

	Parameters
	----------
	tree:
		GEPASearchTree for genealogy + admission.
	frontier:
		GEPAParetoFrontier for sampling parents.
	mutator:
		GEPAMutator implementing the mutation operator.
	evaluate_fn:
		Callable: (prompt, eval_batch) -> predictions matrix (n_samples, n_objectives).

	Algorithm:
	1) sample a node from frontier
	2) mutate it using GEPAMutator 
	3) evaluate child on eval minibatch -> predictions matrix (n_samples, n_objectives)
	4) try_add_candidate() with compare_against='frontier' (default)
	5) repeat max_budget steps
	"""

	tree: GEPASearchTree
	frontier: GEPAParetoFrontier
	mutator: GEPAMutator

	max_budget: int = 100
	compare_against: str = "frontier"

	# --- per-run state ---
	_eval_batch: Optional[Batch] = PrivateAttr(default=None)
	_ground_truth: Optional[np.ndarray] = PrivateAttr(default=None)
	_observer: Optional[ObservabilityManager] = PrivateAttr(default=None)


	@classmethod
	def pre_initialize(cls, data: dict) -> None:
		# GEPA is driven by max_budget; fill base-required fields with safe defaults
		# so a GEPA config doesn't have to specify the linear-loop hyperparameters.
		data.setdefault("steps", int(data.get("max_budget", 100)))
		data.setdefault("batch_size", 1)
		data.setdefault("loss_batch_size", 1)
		data.setdefault("gradient_batch_size", 1)

	# ------------------------------------------------------------------
    # Objective matrix construction (raw values; tree does the metric step)
    # ------------------------------------------------------------------
	def _coerce_objective_value(self, value: Any) -> float:
		try:
			return float(value)
		except (TypeError, ValueError):
			if self.verbosity >= 3:
				print(f"[GEPA] could not coerce objective value {value!r} to float; storing NaN.")
			return float("nan")
		
	def _build_objective_matrix(
        self, predictions: List[PredictionResult], eval_batch: Batch
    ) -> np.ndarray:
		pred_by_id: Dict[str, PredictionResult] = {p.sample_id: p for p in predictions}
		matrix = np.full((len(eval_batch.samples), len(self.tasks)), np.nan, dtype=np.float64)
		for i, sample in enumerate(eval_batch.samples):
			pred = pred_by_id.get(sample.sample_id)
			if pred is None:
				raise ValueError(f"GEPA.evaluate_fn: no prediction for eval sample {sample.sample_id!r}")
			for j, task in enumerate(self.tasks):
				matrix[i, j] = self._coerce_objective_value(pred.task_outputs.get(task.task_name))
		return matrix
	
	def _build_ground_truth_matrix(self, eval_batch: Batch) -> np.ndarray:
		gt = np.full((len(eval_batch.samples), len(self.tasks)), np.nan, dtype=np.float64)
		for i, sample in enumerate(eval_batch.samples):
			for j, task in enumerate(self.tasks):
				gt[i, j] = self._coerce_objective_value(sample.ground_truths.get(task.task_name))
		return gt
	
	@validate
	def evaluate_fn(self, prompt: PromptTemplate, eval_batch: Batch) -> np.ndarray:
		"""Score a prompt on the universal eval batch.

		Returns the raw per-task predicted *values* as an (n_samples, n_objectives)
		matrix. Column j corresponds to self.tasks[j] and tree.metric_classes[j].
		Normalization/metric computation happens in GEPASearchTree.
		"""
		predictor = TaskPredictor.of(self.task_predictor["name"])
		predictions: List[PredictionResult] = predictor.predict(
			eval_batch, prompt, self.task_llm, verbosity=self.verbosity,
			**self._predictor_kwargs(prompt=prompt),
		)
		return self._build_objective_matrix(predictions, eval_batch)

	# ------------------------------------------------------------------
    # Setup: fixed eval set, ground truth, frontier wiring, root seeding
    # ------------------------------------------------------------------
	def _setup(self, dataset: Dataset, initial_prompt: PromptTemplate) -> None:
		if len(self.tree.metric_classes) != len(self.tasks):
			raise ValueError(
				f"GEPA: tree.metric_classes (len={len(self.tree.metric_classes)}) must align "
				f"1:1 and in-order with self.tasks (len={len(self.tasks)})."
			)

		# Fixed training selection batch; never use held-out data for dominance.
		self._eval_batch = self._sample_batch(
			data=dataset.train(), dataset=dataset, step=0, full=True
		)
		self._ground_truth = self._build_ground_truth_matrix(self._eval_batch)

		self.tree.attach_frontier(self.frontier)
		self.tree.set_ground_truth(self._ground_truth)

		root_predictions = self.evaluate_fn(initial_prompt, self._eval_batch)
		self.tree.add_root(
			prompt_template=initial_prompt,
			predictions=root_predictions,
			metadata={"role": "root"},
		)

	@validate
	def step(
		self,
		*,
		step_idx: int,
		train_batch: Batch,
		eval_batch: Optional[Batch] = None,
	) -> Optional[GEPANode]:
		"""
		Run one GEPA step: sample -> mutate -> eval -> admit.

		High-level behavior
		-------------------
		- Sample a parent node from the Pareto frontier.
		- Mutate it via GEPAMutator.
		- Evaluate the candidate on the universal eval batch and attempt admission.

		Args
		----
		step_idx:
			Current optimization step index.
		train_batch:
			Training batch for mutation operator.
		eval_batch:
			Universal eval batch used for dominance scoring. Defaults to the
			cached batch sampled during train()/_setup when not provided.

		Returns
		-------
		Optional[GEPANode]
			Newly admitted node, or None if rejected.
		"""
		eval_batch = eval_batch if eval_batch is not None else self._eval_batch
		if eval_batch is None:
			raise ValueError(
				"GEPA.step: no eval batch available. Call train() (which runs "
				"_setup and caches the universal eval batch) before stepping."
			)

		parent = self.frontier.sample()
		if parent is None:
			if self.verbosity >= 2:
				print(f"[GEPA] step {step_idx}: empty frontier, nothing to mutate.")
			return None

		child_prompt, mutation_meta = self.mutator.mutate(
			parent_prompt=parent.prompt_template,
			train_batch=train_batch,
			task_output_specs=self._predictor_kwargs(prompt=parent.prompt_template)["task_output_specs"],
		)

		child_predictions = self.evaluate_fn(child_prompt, eval_batch)
		if not isinstance(child_predictions, np.ndarray):
			child_predictions = np.asarray(child_predictions, dtype=np.float64)

		meta: Dict[str, Any] = {
			"step": step_idx,
			"parent_id": parent.node_id,
			"mutation": mutation_meta,
		}

		node = self.tree.try_add_candidate(
			prompt_template=child_prompt,
			predictions=child_predictions,
			parent=parent,
			metadata=meta,
			compare_against=self.compare_against,
		)

		if self._observer is not None:
			self._observer.save_prompt(child_prompt, step=step_idx)
			self._observer.record(
				key="gepa_step",
				value={
					"step": step_idx,
					"parent_id": parent.node_id,
					"admitted": node is not None,
					"admitted_id": node.node_id if node is not None else None,
					"frontier_size": self.frontier.size(),
					"tree_size": self.tree.size,
				},
			)

		return node
		
	@validate
	def train(
		self,
		dataset: Dataset,
		initial_prompt: PromptTemplate,
		output_dir: Optional[str] = None,
		start_step: int = 1,
	) -> Dict[str, Any]:
		"""Main entry point, consistent with PromptAlgorithm.train().

		GEPA does not use the linear predict/loss/gradient/optimize loop; instead
		each \"step\" samples a frontier parent, mutates it, evaluates on the fixed
		universal eval batch, and attempts Pareto admission. The signature matches
		the base class so GEPA can be driven exactly like the other algorithms
		(no train_batch_fn / eval_batch_fn).

		Args:
			dataset: Dataset object with train/test data.
			initial_prompt: Initial prompt template (seeds the root node).
			output_dir: Optional output directory (auto-generated if None).
			start_step: Accepted for API parity; GEPA does not support mid-run
				resume, so a value > 1 is logged and otherwise ignored.

		Returns:
			Dict with run_id, run_config, output_dir, final_prompt (best frontier
			node), admitted_nodes, frontier_nodes, and run_logs.
		"""
		run_id: str = datetime.now().strftime("%Y%m%d_%H%M%S")

		if output_dir is None:
			output_dir = (
				f"outputs/{self.class_name}_{dataset.dataset_name}_{self.name}_{run_id}"
			)
		os.makedirs(output_dir, exist_ok=True)
		if self.verbosity >= 1:
			print(f"Output directory: {output_dir}")

		if start_step > 1 and self.verbosity >= 1:
			print(f"[GEPA] start_step={start_step} ignored (resume not supported).")

		run_config: Dict[str, Any] = self._build_run_config(
			initial_prompt=initial_prompt, start_step=start_step
		)
		observer: ObservabilityManager = ObservabilityManager(
			output_dir=output_dir, verbosity=self.verbosity
		)
		run_config["evaluation_settings"] = self._evaluation_settings(dataset)
		observer.log_config(run_config)
		observer.save_prompt(initial_prompt, step=0)
		self._observer = observer

		self._input_col_labels = initial_prompt.input_col_labels
		self._task_output_specs = {
			task.task_name: dataset.task_output_specs[task.task_name]
			for task in self.tasks
			if task.task_name in dataset.task_output_specs
		}
		self._task_demonstrations = []

		# Fixed eval set, ground truth, frontier wiring, root seeding.
		self._setup(dataset, initial_prompt)

		# Step 0 baseline: the root prompt was evaluated during _setup.
		root = self.tree.root
		if root is not None:
			observer.record(
				key="gepa_root",
				value={
					"node_id": root.node_id,
					"metric_vector": self.tree.metric_vector(root).tolist(),
				},
			)

		train_data: pd.DataFrame = dataset.train()
		admitted: List[GEPANode] = []
		current_step: int = 0
		try:
			for step in ProgressBar(
				list(range(1, int(self.max_budget) + 1)),
				desc="GEPA Progress",
				disable=self.verbosity == 1,
				style="notebook",
			):
				current_step = step
				observer.log_step_start(step)

				train_batch: Batch = self._sample_batch(
					data=train_data, dataset=dataset, step=step
				)
				node = self.step(
					step_idx=step,
					train_batch=train_batch,
					eval_batch=self._eval_batch,
				)
				if node is not None:
					admitted.append(node)

				self._record_algorithm_state(observer=observer)
				observer.log_step_end(step)

			best = self._select_best_node()
			final_path = observer.save_prompt(best.prompt_template if best else initial_prompt, step=int(self.max_budget), final=True)
			observer.finalize()
		except Exception as e:
			observer.log_error(current_step, format_exception_msg(e))
			raise

		best_node = self._select_best_node()
		final_prompt = best_node.prompt_template if best_node is not None else initial_prompt

		run_logs = None
		try:
			run_logs = ObservabilityManager.read_run_logs(output_dir)
		except (IOError, FileNotFoundError, OSError):
			pass

		if self.verbosity >= 1:
			print(f"\nGEPA complete! Frontier size={self.frontier.size()}, "
				f"admitted={len(admitted)}. Results: {output_dir}")

		return {
			"run_id": run_id,
			"run_config": run_config,
			"output_dir": output_dir,
			"final_prompt": final_prompt,
			"final_prompt_artifact": os.path.join(output_dir, final_path),
			"admitted_nodes": admitted,
			"frontier_nodes": self.frontier.nodes,
			"run_logs": run_logs,
		}


	def _select_best_node(self) -> Optional[GEPANode]:
		"""Pick the frontier node with the highest mean normalized metric vector."""
		candidates = self.frontier.nodes or self.tree.nodes
		if not candidates:
			return None
		return max(
			candidates,
			key=lambda n: float(np.mean(self.tree.metric_vector(n))),
		)
	
	# ------------------------------------------------------------------
    # ABC contract (GEPA keeps its own loop; these just satisfy the base)
    # ------------------------------------------------------------------
	def _get_algorithm_context(self, step: int, batch: Optional[Batch] = None) -> Dict[str, Any]:
		return {
			"loss_task_strategy": self.mutator.loss_task_strategy,
			"gradient_task_strategy": self.mutator.gradient_task_strategy,
			"optimizer_task_strategy": self.mutator.optimizer_task_strategy,
			"loss_functions": self.mutator.loss_functions,
		}

	def _update_state(self, *args: Any, **kwargs: Any) -> None:
		# GEPA state lives in the tree/frontier, updated in step(); nothing to do here.
		return None

	def _serialize_algorithm_context(self, *, step: int) -> Dict[str, Any]:
		ctx = self._get_algorithm_context(step)
		ctx.pop("loss_functions", None)  # not reliably JSON-serializable
		return {"step": step, **ctx}

	def _serialize_algorithm_state(self) -> Dict[str, Any]:
		return {
			"tree_size": self.tree.size,
			"frontier_size": self.frontier.size(),
			"frontier_node_ids": [n.node_id for n in self.frontier.nodes],
			"frontier_metric_vectors": {
				n.node_id: self.tree.metric_vector(n).tolist() for n in self.frontier.nodes
			},
		}


# ---------------------------------------------------------------------
# Default "accuracy-like" correct_fn helper (SummEval-style)
# ---------------------------------------------------------------------


def default_accuracy_correct_fn(
	*,
	predictions: np.ndarray,
	ground_truth: np.ndarray,
	objective_index: int = 0,
	threshold: float = 0.5,
) -> np.ndarray:
	"""
	Default correctness mask used for frontier sampling.

	High-level behavior
	-------------------
	- Compute per-sample correctness for one designated “accuracy” objective column.
	- Use correctness only for sampling weights (win counts), not for Pareto dominance.
	- Intended as a simple default; replace with task-specific accuracy if needed.

	Common pattern:
	- If objective_index corresponds to an "accuracy" objective where values are
	  in [0,1], then correctness can be ">= threshold".
	- If you store hard {0,1} accuracy per sample, threshold=0.5 works.

	Returns
	-------
	np.ndarray
		Boolean array of shape (n_samples,) indicating "correct" per sample.
	"""
	pred = np.asarray(predictions)
	gt = np.asarray(ground_truth)

	if pred.ndim != 2 or gt.ndim != 2:
		raise ValueError("predictions and ground_truth must both be 2D arrays.")
	if pred.shape != gt.shape:
		raise ValueError(f"predictions shape {pred.shape} must match ground_truth shape {gt.shape}")

	col_pred = pred[:, int(objective_index)]
	col_gt = gt[:, int(objective_index)]

	# If gt is 0/1 and pred is 0/1, this behaves as exact match.
	# If pred is a probability/score, this becomes thresholded accuracy.
	return (col_pred >= float(threshold)) == (col_gt >= float(threshold))


class GEPAOptimizer(PromptOptimizer):
    """Compatibility mode optimizes only instruction text, preserving criteria unchanged.

    
    GEPA-specific Prompt Optimizer.

    Design goal:
    - Uses the same PromptOptimizer base contract:
        optimize() -> calls create_meta_prompt() -> llm -> parse_meta_prompt_response()
    - Supports the same optimizer_task_strategy knob:
        - "combine_all_tasks": single call, returns a JSON dict of instructions
        - "separate_tasks": K calls, returns one instruction per task (no JSON)
    - Uses <CONTEXT> with forward-pass examples (inputs + outputs) and <FEEDBACK>
      containing the (possibly aggregated) textual gradients.
    """

    aliases = ["gepa", "GEPA"]

    @validate
    def optimize(
        self,
        gradients: Dict[Task, List[TextGradient]],
        current_prompt: PromptTemplate,
        tasks: List[Task],
        llm_pool: Any,
        verbosity: int = 1,
        *,
        trajectory: Optional[PromptTrajectory] = None,
        batch: Optional[Batch] = None,
        task_demonstrations: Optional[List[DatasetSample]] = None,
        input_col_labels: Optional[Dict[str, str]] = None,
        predictions: Optional[List[PredictionResult]] = None,
        ground_truths: Optional[List[DatasetSample]] = None,
        optimizer_task_strategy: Optional[str] = None,
        **kwargs: Any,
    ) -> OptimizerResult:
        if optimizer_task_strategy is None:
            raise ValueError(
                "GEPAOptimizer.optimize: optimizer_task_strategy must be provided explicitly."
				"Pass it from GEPA._get_algorithm_context."
            )
        if optimizer_task_strategy not in (SEPARATE_TASKS, COMBINE_ALL_TASKS):
            raise ValueError(
                f"GEPAOptimizer: unknown optimizer_task_strategy={optimizer_task_strategy!r}. "
                f"Must be {SEPARATE_TASKS!r} or {COMBINE_ALL_TASKS!r}."
            )

        if optimizer_task_strategy == SEPARATE_TASKS:
            return self._optimize_separate(
                gradients=gradients,
                current_prompt=current_prompt,
                tasks=tasks,
                llm_pool=llm_pool,
                verbosity=verbosity,
                predictions=predictions,
                ground_truths=ground_truths,
                input_col_labels=input_col_labels,
                **kwargs,
            )

        # Default path: base class does (create_meta_prompt -> llm -> parse)
        return super().optimize(
            gradients=gradients,
            current_prompt=current_prompt,
            tasks=tasks,
            llm_pool=llm_pool,
            verbosity=verbosity,
            trajectory=trajectory,
            batch=batch,
            task_demonstrations=task_demonstrations,
            input_col_labels=input_col_labels,
            predictions=predictions,
            ground_truths=ground_truths,
            optimizer_task_strategy=optimizer_task_strategy,
            **kwargs,
        )

    def _optimize_separate(
        self,
        *,
        gradients: Dict[Task, List[TextGradient]],
        current_prompt: PromptTemplate,
        tasks: List[Task],
        llm_pool: Any,
        verbosity: int,
        predictions: Optional[List[PredictionResult]] = None,
        ground_truths: Optional[List[DatasetSample]] = None,
        input_col_labels: Optional[Dict[str, str]] = None,
        **kwargs: Any,
    ) -> OptimizerResult:
		
        if predictions is None:
            raise ValueError(
                "GEPAOptimizer separate_tasks mode requires 'predictions' "
                "to build per-task <CONTEXT> blocks."
            )
        if ground_truths is None:
            raise ValueError(
                "GEPAOptimizer separate_tasks mode requires 'ground_truths' "
                "to build per-task <CONTEXT> blocks."
            )

        all_meta_prompts: List[str] = []
        all_new_instruction_texts: Dict[str, str] = {}

        for task in tasks:
            if task not in gradients:
                raise ValueError(
                    f"GEPA.create_meta_prompt: task {task.task_name!r} not found in "
                    f"gradients dict. Available: {[t.task_name for t in gradients.keys()]}."
                )
            all_meta_prompts.append(
                self._create_single_task_meta_prompt(
                    gradients=gradients[task],
                    task=task,
                    current_prompt=current_prompt,
                    predictions=predictions,
                    ground_truths=ground_truths,
                    input_col_labels=current_prompt.input_col_labels,
                )
            )

        prompts_to_send = apply_prompt_suffix(all_meta_prompts, llm_pool)
        responses: List[str] = llm_pool.call_llm_batch(
            prompts=prompts_to_send,
            verbosity=verbosity,
        ).result(timeout=promptmoo_config.defaults.batch_invocation_timeout)

        if len(responses) != len(tasks):
            raise ValueError(
                f"GEPAOptimizer separate_tasks: expected {len(tasks)} responses, got {len(responses)}"
            )

        for task, response in zip(tasks, responses):
            instruction = strip_smart_quotes(str(response).strip())
            if len(instruction) == 0:
                instruction = task.task_instruction
            all_new_instruction_texts[task.task_name] = instruction

        all_new_instructions: Dict[str, TaskInstruction] = carry_instruction_criteria(
            prompt=current_prompt, instructions=all_new_instruction_texts,
        )

        updated_tasks: List[Task] = [
            Task(
                task_name=t.task_name,
                task_description=t.task_description,
                task_instruction=all_new_instructions[t.task_name].instructions,
                gt_col=t.gt_col,
            )
            for t in tasks
        ]

        new_prompt = PromptTemplate(
            skeleton=current_prompt.skeleton,
            prefix=current_prompt.prefix,
            evaluation_directive=current_prompt.evaluation_directive,
            instruction=all_new_instructions,
            tasks=updated_tasks,
            input_col_labels=current_prompt.input_col_labels,
            task_output_formats=current_prompt.task_output_formats,
            task_output_mappings=current_prompt.task_output_mappings,
        )

        combined_meta = "\n\n---\n\n".join(all_meta_prompts)
        return OptimizerResult(
            new_prompt=new_prompt,
            meta_prompt=combined_meta,
            raw_response=str(all_new_instructions),
        )

    def _create_single_task_meta_prompt(
        self,
        *,
        gradients: List[TextGradient],
        task: Task,
        current_prompt: PromptTemplate,
        predictions: List[PredictionResult],
        ground_truths: List[DatasetSample],
        input_col_labels: Dict[str, str],
    ) -> str:
		
        if task.task_name not in current_prompt.instruction:
            raise ValueError(
                f"GEPA._create_single_task_meta_prompt: task {task.task_name!r} "
                f"not found in current_prompt.instruction. "
                f"Available: {list(current_prompt.instruction.keys())}."
            )

        feedback_text = "\n".join(f"  - {g.gradient_text}" for g in gradients)

        context_block = self._build_context_block(
            predictions=predictions,
            ground_truths=ground_truths,
            prompt_template=current_prompt,
            input_col_labels=input_col_labels,
            task_name_filter=task.task_name,
            feedback_text=feedback_text,
        )

        return f"""
You are part of a mutation system that improves task instructions.
You will receive feedback and must rewrite the instruction accordingly.

<ROLE>
instruction for the '{task.task_name}' task in the system prompt to a language model
</ROLE>

<VARIABLE>
{current_prompt.instruction[task.task_name].instructions}
</VARIABLE>

Here is the context and feedback:
{context_block}

Rewrite ONLY the improved instruction text for '{task.task_name}'.
Do not output JSON, quotes, or extra formatting.
""".strip()

    @validate
    def create_meta_prompt(
        self,
        *,
        gradients: Dict[Task, List[TextGradient]],
        current_prompt: PromptTemplate,
        tasks: List[Task],
        trajectory: Optional[PromptTrajectory] = None,
        batch: Optional[Batch] = None,
        task_demonstrations: Optional[List[DatasetSample]] = None,
        input_col_labels: Optional[Dict[str, str]] = None,
        predictions: Optional[List[PredictionResult]] = None,
        ground_truths: Optional[List[DatasetSample]] = None,
        optimizer_task_strategy: Optional[str] = None,
        **kwargs: Any,
    ) -> str:
        # combine_all_tasks mode meta-prompt (single call -> JSON)
        resolved_predictions : List[PredictionResult] = predictions or []
        resolved_ground_truths : List[DatasetSample] = ground_truths or []

        gradient_text : str = self._format_gradients_for_meta_prompt(gradients)

        current_instructions_text = ",\n".join(
            [f'  "{t.task_name}": "{current_prompt.instruction[t.task_name].instructions}"' for t in tasks]
        )

        context_block: str = self._build_context_block(
            predictions=resolved_predictions,
            ground_truths=resolved_ground_truths,
            prompt_template=current_prompt,
            input_col_labels=input_col_labels or current_prompt.input_col_labels,
            feedback_text=gradient_text,
        )

        example_instruction: str = ",\n".join(
            [f'      "{t.task_name}": "Improved instruction for {t.task_name}."' for t in tasks]
        )

        return f"""You are part of a mutation system that improves task instructions.
Use the feedback to rewrite the instructions.

<ROLE>
task instructions in the system prompt to a language model
</ROLE>

<VARIABLE>
{current_instructions_text}
</VARIABLE>

Here is the context and feedback:
{context_block}

Return EXACTLY ONE JSON object and nothing else, with this shape:
{{
  "instructions": {{
{example_instruction}
  }}
}}
""".strip()

    @validate
    def parse_meta_prompt_response(
        self,
        *,
        response: str,
        tasks: List[Task],
        current_prompt: PromptTemplate,
        **kwargs: Any,
    ) -> Dict[str, TaskInstruction]:
        task_names: List[str] = [t.task_name for t in tasks]
        result: Dict[str, str] = extract_instructions_json(response, task_names=task_names)
        for t in tasks:
            if t.task_name not in result:
                result[t.task_name] = t.task_instruction
        return carry_instruction_criteria(prompt=current_prompt, instructions=result)

    @staticmethod
    def _format_gradients_for_meta_prompt(
        gradients: Dict[Task, List[TextGradient]],
    ) -> str:
        formatted: List[str] = []
        for task, grad_list in gradients.items():
            task_header: str = f"Feedback for task '{task.task_name}':"
            per_instance: List[str] = [f"  - {g.gradient_text}" for g in grad_list]
            formatted.append(task_header + "\n" + "\n".join(per_instance))
        return "\n\n---\n\n".join(formatted)

    @staticmethod
    def _build_context_block(
        *,
        predictions: List[PredictionResult],
        ground_truths: List[DatasetSample],
        prompt_template: PromptTemplate,
        input_col_labels: Dict[str, str],
        task_name_filter: Optional[str] = None,
        feedback_text: Optional[str] = None,
    ) -> str:
        if len(predictions) == 0 or len(ground_truths) == 0:
            # if feedback_text:
            #     return f"<CONTEXT>\n<FEEDBACK>\n{feedback_text}\n</FEEDBACK>\n</CONTEXT>"
            return ""
			
        role_description: str = (
            f"the '{task_name_filter}' instruction"
            if task_name_filter is not None
            else "the task instructions"
        )

        lines: List[str] = ["<CONTEXT>", ""]
        lines.append(
            "<LM_SYSTEM_PROMPT>\n"
            f"{prompt_template.render_instructions(task_filter=task_name_filter)}\n"
            "</LM_SYSTEM_PROMPT>\n"
        )
        lines.append("")

        num_examples = min(len(predictions), len(ground_truths))
        for idx in range(num_examples):
            pred : PredictionResult = predictions[idx]
            gt : DatasetSample = ground_truths[idx]

            lines.append("<CONVERSATION>")
            lines.append("<LM_INPUT>")
            for col, val in gt.inputs.items():
                label: str = input_col_labels[col]
                lines.append(f"{label}: {val}")
            lines.append("</LM_INPUT>\n")
            lines.append("")

            lines.append("<LM_OUTPUT>")
            if task_name_filter is not None:
                if task_name_filter not in pred.task_outputs:
                    raise ValueError(
                        f"GEPAOptimizer._build_context_block: "
                        f"task_name_filter={task_name_filter!r} not found in "
                        f"pred.task_outputs. "
                        f"Available: {list(pred.task_outputs.keys())}."
                    )
                lines.append(f"{task_name_filter}: {pred.task_outputs[task_name_filter]}")
            else:
                lines.append(pred.raw_response)
            lines.append("</LM_OUTPUT>")
            lines.append("</CONVERSATION>\n")

        if feedback_text is not None:
            lines.append(
                f"Here is the feedback we got for {role_description} in the conversations:"
            )
            lines.append("")
            lines.append("<FEEDBACK>")
            lines.append(feedback_text)
            lines.append("</FEEDBACK>")
            lines.append("")

        lines.append("</CONTEXT>")

        return "\n".join(lines)
	
class GEPAGradientComputer(GradientComputer):
	"""GEPA Gradient Computer"""
	aliases = ["GEPA", "gepa"]

	@validate
	def compute(
        self,
        feedbacks: Dict[Task, List[Union[NumericFeedback, TextualFeedback]]],
        prompt_template: PromptTemplate,
        tasks: List[Task],
        llm_pool: Any,  # LLMPool protocol; see types.py
        gradient_batch_size: int,
        verbosity: int = 1,
        *,
        use_textual_feedback: bool = False,
        predictions: Optional[List[PredictionResult]] = None,
        ground_truths: Optional[List[DatasetSample]] = None,
        input_col_labels: Optional[Dict[str, str]] = None,
        gradient_task_strategy: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[Task, List[TextGradient]]:
		if predictions is None:
			raise ValueError(
                "GEPAGradientComputer requires 'predictions' to build "
                "backward-pass prompts with <LM_INPUT> and <LM_OUTPUT> context."
            )
		if ground_truths is None:
			raise ValueError(
                "GEPAGradientComputer requires 'ground_truths' to build "
                "backward-pass prompts with <LM_INPUT> context."
            )
		
		pred_by_sample: Dict[str, PredictionResult] = {}
		for p in predictions:
			pred_by_sample[p.sample_id] = p
		
		gt_by_sample: Dict[str, DatasetSample] = {}
		for g in ground_truths:
			gt_by_sample[g.sample_id] = g

		if gradient_task_strategy is None:
			raise ValueError(
				"GEPAGradientComputer.compute: gradient_task_strategy must be "
				"provided explicitly. Pass it from GEPA._get_algorithm_context."
			)
		if gradient_task_strategy not in (SEPARATE_TASKS, COMBINE_ALL_TASKS):
			raise ValueError(
				f"GEPAGradGradientComputer: unknown gradient_task_strategy={gradient_task_strategy!r}. "
				f"Must be {SEPARATE_TASKS!r} or {COMBINE_ALL_TASKS!r}."
			)

		if gradient_task_strategy == COMBINE_ALL_TASKS:
			return self._compute_combined(
				feedbacks=feedbacks,
				prompt_template=prompt_template,
				tasks=tasks,
				llm_pool=llm_pool,
				gradient_batch_size=gradient_batch_size,
				pred_by_sample=pred_by_sample,
				gt_by_sample=gt_by_sample,
				input_col_labels=prompt_template.input_col_labels,
				verbosity=verbosity,
			)
		return self._compute_separate(
			feedbacks=feedbacks,
			prompt_template=prompt_template,
			tasks=tasks,
			llm_pool=llm_pool,
			gradient_batch_size=gradient_batch_size,
			pred_by_sample=pred_by_sample,
			gt_by_sample=gt_by_sample,
			input_col_labels=prompt_template.input_col_labels,
			verbosity=verbosity,
		)
	
	def _compute_separate(
        self,
        *,
        feedbacks: Dict[Task, List[Union[NumericFeedback, TextualFeedback]]],
        prompt_template: PromptTemplate,
        tasks: List[Task],
        llm_pool: Any,  # LLMPool protocol; see types.py
        gradient_batch_size: int,
        pred_by_sample: Dict[str, PredictionResult],
        gt_by_sample: Dict[str, DatasetSample],
        input_col_labels: Dict[str, str],
        verbosity: int,
    ) -> Dict[Task, List[TextGradient]]:
		"""Separate-tasks mode: K gradient prompts per instance."""
		result: Dict[Task, List[TextGradient]] = {}

		for task, feedback_list in feedbacks.items():
			if len(feedback_list) == 0:
				result[task] = []
				continue

			feedback_batches: List[List[Union[NumericFeedback, TextualFeedback]]] = (
				self._batch_feedbacks(
					feedbacks=feedback_list,
					batch_size=gradient_batch_size,
				)
			)

			prompts: List[str] = []
			for fb_batch in feedback_batches:
				grad_prompt: str = self._build_gepa_gradient_prompt(
					feedbacks=fb_batch,
					task=task,
					prompt_template=prompt_template,
					pred_by_sample=pred_by_sample,
					gt_by_sample=gt_by_sample,
					input_col_labels=input_col_labels,
				)
				prompts.append(grad_prompt)

			gradients: List[TextGradient] = []
			if len(prompts) > 0:
				try:
					prompts = apply_prompt_suffix(prompts, llm_pool)
					responses: List[str] = llm_pool.call_llm_batch(
						prompts=prompts, verbosity=verbosity
					).result(timeout=promptmoo_config.defaults.batch_invocation_timeout)

					for fb_batch, prompt, response in zip(
						feedback_batches, prompts, responses
					):
						feedback_ids: List[str] = []
						for fb in fb_batch:
							if len(fb.aggregated_from_samples) > 0:
								feedback_ids.extend(fb.aggregated_from_samples)

						gradient: TextGradient = TextGradient(
							task_name=task.task_name,
							gradient_text=response,
							based_on_feedbacks=feedback_ids,
							gradient_prompt=prompt,
						)
						gradients.append(gradient)
				except (RuntimeError, TimeoutError, ValueError) as e:
					raise RuntimeError(
						f"Failed to compute gradient for {task.task_name}:\n"
						f"{format_exception_msg(e)}"
					) from e

			result[task] = gradients

		return result
	
	def _compute_combined(
        self,
        *,
        feedbacks: Dict[Task, List[Union[NumericFeedback, TextualFeedback]]],
        prompt_template: PromptTemplate,
        tasks: List[Task],
        llm_pool: Any,  # LLMPool protocol; see types.py
        gradient_batch_size: int,
        pred_by_sample: Dict[str, PredictionResult],
        gt_by_sample: Dict[str, DatasetSample],
        input_col_labels: Dict[str, str],
        verbosity: int,
    ) -> Dict[Task, List[TextGradient]]:
		sample_to_feedbacks: Dict[str, List[TextualFeedback]] = {}
		for task, feedback_list in feedbacks.items():
			for fb in feedback_list:
				if not isinstance(fb, TextualFeedback):
					continue
				for sid in fb.aggregated_from_samples:
					if sid not in sample_to_feedbacks:
						sample_to_feedbacks[sid] = []
					sample_to_feedbacks[sid].append(fb)

		if len(sample_to_feedbacks) == 0:
			return {task: [] for task in tasks}

		sample_groups: List[List[TextualFeedback]] = list(sample_to_feedbacks.values())

		prompts: List[str] = []
		for fb_group in sample_groups:
			grad_prompt: str = self._build_gepa_combined_gradient_prompt(
				feedbacks=fb_group,
				tasks=tasks,
				prompt_template=prompt_template,
				pred_by_sample=pred_by_sample,
				gt_by_sample=gt_by_sample,
				input_col_labels=input_col_labels,
			)
			prompts.append(grad_prompt)

		combined_gradients: List[TextGradient] = []
		if len(prompts) > 0:
			try:
				prompts = apply_prompt_suffix(prompts, llm_pool)
				responses: List[str] = llm_pool.call_llm_batch(
					prompts=prompts, verbosity=verbosity
				).result(timeout=promptmoo_config.defaults.batch_invocation_timeout)

				for fb_group, prompt, response in zip(
					sample_groups, prompts, responses
				):
					feedback_ids: List[str] = []
					for fb in fb_group:
						feedback_ids.extend(fb.aggregated_from_samples)

					gradient: TextGradient = TextGradient(
						task_name="_combined",
						gradient_text=response,
						based_on_feedbacks=feedback_ids,
						gradient_prompt=prompt,
					)
					combined_gradients.append(gradient)
			except (RuntimeError, TimeoutError, ValueError) as e:
				raise RuntimeError(
					f"Failed to compute combined gradient:\n{format_exception_msg(e)}"
				) from e

		result: Dict[Task, List[TextGradient]] = {}
		for task in tasks:
			result[task] = [
				TextGradient(
					task_name=task.task_name,
					gradient_text=g.gradient_text,
					based_on_feedbacks=g.based_on_feedbacks,
					gradient_prompt=g.gradient_prompt,
				)
				for g in combined_gradients
			]

		return result
	
	@staticmethod
	def _build_gepa_gradient_prompt(
		*,
		feedbacks: List[Union[NumericFeedback, TextualFeedback]],
		task: Task,
		prompt_template: PromptTemplate,
		pred_by_sample: Dict[str, PredictionResult],
		gt_by_sample: Dict[str, DatasetSample],
		input_col_labels: Dict[str, str],
	) -> str:
		current_instruction: str = prompt_template.instruction[task.task_name].instructions

		prompt: str = GEPA_BACKWARD_SYSTEM_PROMPT + "\n\n"
		prompt += (
			"You will give feedback to a variable with the following role: "
			f"<ROLE> instruction for the '{task.task_name}' task in the system prompt "
			f"to a language model </ROLE>. "
			"Here is a conversation with a language model (LM):\n\n"
		)

		for fb in feedbacks:
			if not isinstance(fb, TextualFeedback):
				continue

			sample_ids: List[str] = fb.aggregated_from_samples
			for sid in sample_ids:
				if sid not in pred_by_sample:
					raise ValueError(
						f"GEPAGradientComputer: sample_id {sid!r} not found in "
						f"pred_by_sample. Available: {list(pred_by_sample.keys())}."
					)
				if sid not in gt_by_sample:
					raise ValueError(
						f"GEPAGradientComputer: sample_id {sid!r} not found in "
						f"gt_by_sample. Available: {list(gt_by_sample.keys())}."
					)

				pred_obj: PredictionResult = pred_by_sample[sid]
				gt_obj: DatasetSample = gt_by_sample[sid]

				prompt += (
					f"<LM_SYSTEM_PROMPT>\n"
					f"{prompt_template.render_instructions(task_filter=task.task_name)}\n"
					f"</LM_SYSTEM_PROMPT>\n\n"
				)

				prompt += "<LM_INPUT>\n"
				for col, val in gt_obj.inputs.items():
					label: str = input_col_labels[col]
					text: str = str(val)
					prompt += f"{label}: {text}\n"
				prompt += "</LM_INPUT>\n\n"

				pred_val: str = str(pred_obj.task_outputs[task.task_name])
				prompt += (
					f"<LM_OUTPUT>\n"
					f"{task.task_name}: {pred_val}\n"
					f"</LM_OUTPUT>\n\n"
				)

			prompt += (
				"This conversation is part of a larger system. "
				"The <LM_OUTPUT> was later used as prediction from the language model.\n\n"
				"<OBJECTIVE_FUNCTION>Your goal is to give feedback to the variable "
				"to address the following feedback on the LM_OUTPUT: "
				f"{fb.feedback_text} </OBJECTIVE_FUNCTION>\n\n"
			)

		prompt += (
			f"We are interested in giving feedback to the instruction for the "
			f"'{task.task_name}' task in the system prompt to a language model "
			f"for this conversation. Specifically, give feedback to the following "
			f"span of text:\n\n"
			f"<VARIABLE> {current_instruction} </VARIABLE>\n\n"
			f"Given the above history, describe how the instruction for the "
			f"'{task.task_name}' task in the system prompt to a language model "
			f"could be improved to improve the <OBJECTIVE_FUNCTION>. "
			f"Write exactly 3 paragraphs:\n"
			f"Paragraph 1: What is working well in the current instruction and should be preserved.\n"
			f"Paragraph 2: What specific problems in the instruction led to incorrect predictions.\n"
			f"Paragraph 3: Concrete strategies to improve the instruction while preserving what works."
		)

		return prompt
	

	@staticmethod
	def _build_gepa_combined_gradient_prompt(
		*,
		feedbacks: List[Union[NumericFeedback, TextualFeedback]],
		tasks: List[Task],
		prompt_template: PromptTemplate,
		pred_by_sample: Dict[str, PredictionResult],
		gt_by_sample: Dict[str, DatasetSample],
		input_col_labels: Dict[str, str],
	) -> str:
		"""
		Build a combined all-tasks backward-pass prompt (combine_all_tasks mode).

		- <LM_OUTPUT> shows the full model output (all tasks' predictions).
		- <VARIABLE> shows all task instructions.
		- <OBJECTIVE_FUNCTION> contains feedback from all tasks.
		"""

		all_instructions: str = "\n".join(
			f"  {tn}: {instr.instructions}" for tn, instr in prompt_template.instruction.items()
		)
		task_names_str: str = ", ".join(t.task_name for t in tasks)

		prompt: str = GEPA_BACKWARD_SYSTEM_PROMPT + "\n\n"
		prompt += (
			"You will give feedback to variables with the following role: "
			f"<ROLE> instructions for tasks ({task_names_str}) in the system prompt "
			f"to a language model </ROLE>. "
			"Here is a conversation with a language model (LM):\n\n"
		)

		seen_samples: Set[str] = set()
		for fb in feedbacks:
			if not isinstance(fb, TextualFeedback):
				continue

			for sid in fb.aggregated_from_samples:
				if sid in seen_samples:
					continue
				seen_samples.add(sid)

				if sid not in pred_by_sample:
					raise ValueError(
						f"GEPAGradientComputer: sample_id {sid!r} not found in pred_by_sample. "
						f"Available: {list(pred_by_sample.keys())}."
					)
				if sid not in gt_by_sample:
					raise ValueError(
						f"GEPAGradientComputer: sample_id {sid!r} not found in gt_by_sample. "
						f"Available: {list(gt_by_sample.keys())}."
					)

				pred_obj: PredictionResult = pred_by_sample[sid]
				gt_obj: DatasetSample = gt_by_sample[sid]

				prompt += (
					f"<LM_SYSTEM_PROMPT>\n"
					f"{prompt_template.render_instructions()}\n"
					f"</LM_SYSTEM_PROMPT>\n\n"
				)

				prompt += "<LM_INPUT>\n"
				for col, val in gt_obj.inputs.items():
					label: str = input_col_labels[col]
					text: str = str(val)
					prompt += f"{label}: {text}\n"
				prompt += "</LM_INPUT>\n\n"

				# Full raw response (all tasks)
				prompt += f"<LM_OUTPUT>\n{pred_obj.raw_response}\n</LM_OUTPUT>\n\n"

		prompt += (
			"This conversation is part of a larger system. "
			"The <LM_OUTPUT> was later used as predictions from the language model.\n\n"
		)

		# De-duplicate feedback texts (often repeated across aggregated items)
		seen_feedback_texts: Set[str] = set()
		feedback_parts: List[str] = []
		for fb in feedbacks:
			if not isinstance(fb, TextualFeedback):
				continue
			if fb.feedback_text in seen_feedback_texts:
				continue
			seen_feedback_texts.add(fb.feedback_text)
			feedback_parts.append(f"Feedback for {fb.task_name}:\n{fb.feedback_text}")

		if len(feedback_parts) > 0:
			concatenated_feedback: str = "\n\n".join(feedback_parts)
			prompt += (
				"<OBJECTIVE_FUNCTION>Your goal is to "
				"give feedback to the variable to address the following "
				"feedback on the LM_OUTPUT:\n\n"
				f"{concatenated_feedback} "
				"</OBJECTIVE_FUNCTION>\n\n"
			)

		prompt += (
			"We are interested in giving feedback to the instructions for tasks "
			f"({task_names_str}) in the system prompt to a language model "
			"for this conversation. Specifically, give feedback to the following:\n\n"
			f"<VARIABLE>\n{all_instructions}\n</VARIABLE>\n\n"
			"Given the above history, describe how the instructions for tasks "
			f"({task_names_str}) in the system prompt to a language model "
			"could be improved to improve the <OBJECTIVE_FUNCTION>. "
			"Write exactly 3 paragraphs:\n"
			"Paragraph 1: What is working well in the current instructions and should be preserved.\n"
			"Paragraph 2: What specific problems in the instructions led to incorrect predictions.\n"
			"Paragraph 3: Concrete strategies to improve the instructions while preserving what works."
		)

		return prompt
	
class GEPALossComputer(LossComputer):
    """GEPA-specific Loss Computer.

    Produces per-instance textual feedback (the <OBJECTIVE_FUNCTION> signal used
    downstream by GEPAGradientComputer).

    Multi-task strategy (loss_task_strategy):
      - "separate_tasks" (default): K independent loss calls per instance.
      - "combine_all_tasks": 1 loss call per instance covering all tasks.

    Notes:
      - This expects loss_batch_size=1.
    """

    aliases = ["gepa"]

    @validate
    def compute(
        self,
        predictions: List[PredictionResult],
        ground_truths: List[DatasetSample],
        tasks: List[Task],
        prompt_template: PromptTemplate,
        llm_pool: Optional[Any],
        loss_batch_size: int,
        verbosity: int = 1,
        *,
        loss_functions: Optional[Dict[str, Dict[str, Any]]] = None,
        input_col_labels: Optional[Dict[str, str]] = None,
        loss_task_strategy: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[Task, List[Union[NumericFeedback, TextualFeedback]]]:
        if llm_pool is None:
            raise ValueError(
                "GEPALossComputer requires an LLM pool for textual feedback generation"
            )
        if loss_functions is None:
            raise ValueError(f"{self.__class__.__name__}.compute() requires 'loss_functions'")
        if loss_task_strategy is None:
            raise ValueError(
                "GEPALossComputer.compute: loss_task_strategy must be provided explicitly."
            )
        if loss_task_strategy not in (SEPARATE_TASKS, COMBINE_ALL_TASKS):
            raise ValueError(
                f"GEPALossComputer: unknown loss_task_strategy={loss_task_strategy!r}. "
                f"Must be {SEPARATE_TASKS!r} or {COMBINE_ALL_TASKS!r}."
            )

        resolved_input_col_labels: Dict[str, str] = (
            input_col_labels if input_col_labels is not None else prompt_template.input_col_labels
        )

        if loss_task_strategy == COMBINE_ALL_TASKS:
            return self._compute_combined(
                predictions=predictions,
                ground_truths=ground_truths,
                tasks=tasks,
                llm_pool=llm_pool,
                loss_batch_size=loss_batch_size,
                loss_functions=loss_functions,
                input_col_labels=resolved_input_col_labels,
                verbosity=verbosity,
            )

        return self._compute_separate(
            predictions=predictions,
            ground_truths=ground_truths,
            tasks=tasks,
            llm_pool=llm_pool,
            loss_batch_size=loss_batch_size,
            loss_functions=loss_functions,
            input_col_labels=resolved_input_col_labels,
            verbosity=verbosity,
        )

    def _compute_separate(
        self,
        *,
        predictions: List[PredictionResult],
        ground_truths: List[DatasetSample],
        tasks: List[Task],
        llm_pool: Any,
        loss_batch_size: int,
        loss_functions: Dict[str, Any],
        input_col_labels: Dict[str, str],
        verbosity: int,
    ) -> Dict[Task, List[Union[NumericFeedback, TextualFeedback]]]:
        """Separate-tasks mode: K independent loss calls per instance."""

        result: Dict[Task, List[Union[NumericFeedback, TextualFeedback]]] = {}

        for task in tasks:
            task_name: str = task.task_name
            if task_name not in loss_functions:
                if verbosity >= 2:
                    print(f"Task {task_name} not found in loss_functions")
                continue

            task_batches = LossComputer.batch_predictions(
                predictions=predictions,
                ground_truths=ground_truths,
                task=task,
                batch_size=loss_batch_size,
            )

            feedback_items: List[Union[NumericFeedback, TextualFeedback]] = []
            loss_fn_config: Dict[str, Any] = loss_functions[task_name]

            # numeric loss (optional)
            for pred_batch, gt_batch in task_batches:
                numeric: Optional[NumericFeedback] = self._compute_numeric_loss(
                    predictions=pred_batch,
                    ground_truths=gt_batch,
                    task=task,
                    loss_fn_config=loss_fn_config,
                )
                if numeric is not None:
                    feedback_items.append(numeric)

            # textual loss (LLM)
            prompts: List[str] = []
            for pred_batch, gt_batch in task_batches:
                prompts.append(
                    self._build_gepa_feedback_prompt(
                        predictions=pred_batch,
                        ground_truths=gt_batch,
                        task=task,
                        input_col_labels=input_col_labels,
                    )
                )

            if len(prompts) > 0:
                try:
                    prompts = apply_prompt_suffix(prompts, llm_pool)
                    responses: List[str] = llm_pool.call_llm_batch(
                        prompts=prompts, verbosity=verbosity
                    ).result(timeout=promptmoo_config.defaults.batch_invocation_timeout)

                    for (pred_batch, _gt_batch), prompt, response in zip(
                        task_batches, prompts, responses
                    ):
                        sample_ids: List[str] = [p.sample_id for p in pred_batch]
                        feedback_items.append(
                            TextualFeedback(
                                task_name=task.task_name,
                                feedback_text=response,
                                aggregated_from_samples=sample_ids,
                                feedback_prompt=prompt,
                            )
                        )

                except (RuntimeError, TimeoutError, ValueError) as e:
                    raise RuntimeError(
                        "GEPALossComputer: textual feedback LLM call failed for "
                        f"task {task.task_name}:\n{format_exception_msg(e)}"
                    ) from e

            result[task] = feedback_items

        return result

    def _compute_combined(
        self,
        *,
        predictions: List[PredictionResult],
        ground_truths: List[DatasetSample],
        tasks: List[Task],
        llm_pool: Any,
        loss_batch_size: int,
        loss_functions: Dict[str, Any],
        input_col_labels: Dict[str, str],
        verbosity: int,
    ) -> Dict[Task, List[Union[NumericFeedback, TextualFeedback]]]:
        """Combine-all-tasks mode: 1 loss call per instance covering all tasks."""

        active_tasks: List[Task] = [t for t in tasks if t.task_name in loss_functions]
        if len(active_tasks) == 0:
            return {}

        # Reuse batching helper (it only needs sample_ids alignment)
        task_batches = LossComputer.batch_predictions(
            predictions=predictions,
            ground_truths=ground_truths,
            task=active_tasks[0],
            batch_size=loss_batch_size,
        )

        prompts: List[str] = []
        for pred_batch, gt_batch in task_batches:
            prompts.append(
                self._build_gepa_combined_feedback_prompt(
                    predictions=pred_batch,
                    ground_truths=gt_batch,
                    tasks=active_tasks,
                    input_col_labels=input_col_labels,
                )
            )

        combined_feedbacks: List[TextualFeedback] = []
        if len(prompts) > 0:
            try:
                prompts = apply_prompt_suffix(prompts, llm_pool)
                responses: List[str] = llm_pool.call_llm_batch(
                    prompts=prompts, verbosity=verbosity
                ).result(timeout=promptmoo_config.defaults.batch_invocation_timeout)

                for (pred_batch, _gt_batch), prompt, response in zip(
                    task_batches, prompts, responses
                ):
                    sample_ids: List[str] = [p.sample_id for p in pred_batch]
                    combined_feedbacks.append(
                        TextualFeedback(
                            task_name="_combined",
                            feedback_text=response,
                            aggregated_from_samples=sample_ids,
                            feedback_prompt=prompt,
                        )
                    )

            except (RuntimeError, TimeoutError, ValueError) as e:
                raise RuntimeError(
                    "GEPALossComputer: combined textual feedback LLM call failed:\n"
                    f"{format_exception_msg(e)}"
                ) from e

        # Copy combined textual feedback to each task key + attach per-task numeric
        result: Dict[Task, List[Union[NumericFeedback, TextualFeedback]]] = {}
        for task in active_tasks:
            task_items: List[Union[NumericFeedback, TextualFeedback]] = []
            loss_fn_config: Dict[str, Any] = loss_functions[task.task_name]

            for pred_batch, gt_batch in task_batches:
                numeric: Optional[NumericFeedback] = self._compute_numeric_loss(
                    predictions=pred_batch,
                    ground_truths=gt_batch,
                    task=task,
                    loss_fn_config=loss_fn_config,
                )
                if numeric is not None:
                    task_items.append(numeric)

            task_items.extend(
                TextualFeedback(
                    task_name=task.task_name,
                    feedback_text=fb.feedback_text,
                    aggregated_from_samples=fb.aggregated_from_samples,
                    feedback_prompt=fb.feedback_prompt,
                )
                for fb in combined_feedbacks
            )

            result[task] = task_items

        return result

    # ------------------------------------------------------------------
    # Prompt builders 
    # ------------------------------------------------------------------

    @staticmethod
    def _build_gepa_feedback_prompt(
        *,
        predictions: List[PredictionResult],
        ground_truths: List[DatasetSample],
        task: Task,
        input_col_labels: Dict[str, str],
    ) -> str:
        """Per-instance, per-task loss backward prompt (separate_tasks mode).

        IMPORTANT: Like TextGradLossComputer, this does NOT show the prompt
        template / instructions; it only shows prediction + ground truth + a
        deterministic comparison result.
        """

        task_name: str = task.task_name
        prompt: str = GEPA_BACKWARD_SYSTEM_PROMPT + "\n\n"
        prompt += (
            "You will give feedback to a variable with the following role: "
            f"<ROLE> prediction from the language model for the task: {task_name} </ROLE>. "
            "Here is an evaluation of the variable using a comparison function:\n\n"
        )

        for pred, gt in zip(predictions, ground_truths):
            pred_val: str = str(pred.task_outputs[task_name])
            gt_val: str = str(gt.ground_truths[task_name])

            is_correct: bool = pred_val == gt_val
            if is_correct:
                result_str: str = "CORRECT"
            else:
                try:
                    difference: float = abs(float(pred_val) - float(gt_val))
                    result_str = f"INCORRECT (difference: {difference:.2f})"
                except (ValueError, TypeError):
                    result_str = "INCORRECT"

            prompt += (
                f"Function purpose: Check if the model's prediction matches "
                f"the ground truth for {task_name}.\n\n"
                f"<INPUTS_TO_FUNCTION>\n"
                f"**Model prediction ({task_name})**: {pred_val}\n"
                f"**Ground truth ({task_name})**: {gt_val}\n"
                f"</INPUTS_TO_FUNCTION>\n\n"
                f"<OUTPUT_OF_FUNCTION> {result_str} </OUTPUT_OF_FUNCTION>\n\n"
            )

        prompt += (
            "<OBJECTIVE_FUNCTION>Your goal is to give feedback and criticism "
            "to the variable given the above evaluation output. "
            "Our only goal is to improve the above metric, and nothing else. "
            "</OBJECTIVE_FUNCTION>\n\n"
        )

        pred_values_str: str = str(predictions[0].task_outputs[task_name])
        prompt += (
            "We are interested in giving feedback to the prediction from the "
            f"language model for the task: {task_name} for this conversation. "
            "Specifically, give feedback to the following span of text:\n\n"
            f"<VARIABLE> {pred_values_str} </VARIABLE>\n\n"
            "Given the above evaluation, describe how the prediction could be improved "
            "to improve the <OBJECTIVE_FUNCTION>. "
            "If the prediction is correct, describe why it is correct. "
            "If incorrect, describe specifically what went wrong and what the correct "
            "prediction should look like. Be concise."
        )

        return prompt

    @staticmethod
    def _build_gepa_combined_feedback_prompt(
        *,
        predictions: List[PredictionResult],
        ground_truths: List[DatasetSample],
        tasks: List[Task],
        input_col_labels: Dict[str, str],
    ) -> str:
        """Per-instance, all-tasks loss backward prompt (combine_all_tasks mode)."""

        task_names_str: str = ", ".join(t.task_name for t in tasks)
        prompt: str = GEPA_BACKWARD_SYSTEM_PROMPT + "\n\n"
        prompt += (
            "You will give feedback to a variable with the following role: "
            f"<ROLE> predictions from the language model for tasks: {task_names_str} </ROLE>. "
            "Here is an evaluation of the variable using a comparison function:\n\n"
        )

        for pred, gt in zip(predictions, ground_truths):
            prompt += (
                "Function purpose: Check if the model's predictions match "
                "the ground truth for each task.\n\n"
            )

            prompt += "<INPUTS_TO_FUNCTION>\n"
            prompt += "**Model predictions**:\n"
            for task in tasks:
                pred_val: str = str(pred.task_outputs[task.task_name])
                prompt += f"  {task.task_name}: {pred_val}\n"

            prompt += "\n**Ground truths**:\n"
            for task in tasks:
                gt_val: str = str(gt.ground_truths[task.task_name])
                prompt += f"  {task.task_name}: {gt_val}\n"
            prompt += "</INPUTS_TO_FUNCTION>\n\n"

            prompt += "<OUTPUT_OF_FUNCTION>\n"
            num_correct: int = 0
            for task in tasks:
                p_val: str = str(pred.task_outputs[task.task_name])
                g_val: str = str(gt.ground_truths[task.task_name])
                is_correct: bool = p_val == g_val
                if is_correct:
                    prompt += f"  {task.task_name}: CORRECT\n"
                    num_correct += 1
                else:
                    try:
                        difference: float = abs(float(p_val) - float(g_val))
                        prompt += f"  {task.task_name}: INCORRECT (difference: {difference:.2f})\n"
                    except (ValueError, TypeError):
                        prompt += f"  {task.task_name}: INCORRECT\n"
            prompt += f"  Overall: {num_correct} of {len(tasks)} correct.\n"
            prompt += "</OUTPUT_OF_FUNCTION>\n\n"

        prompt += (
            "<OBJECTIVE_FUNCTION>Your goal is to give feedback and criticism "
            "to the variable given the above evaluation output. "
            "Our only goal is to improve the above metric, and nothing else. "
            "</OBJECTIVE_FUNCTION>\n\n"
        )

        pred_values: List[str] = [
            f"  {t.task_name}: {predictions[0].task_outputs[t.task_name]}" for t in tasks
        ]
        pred_values_str: str = "\n".join(pred_values)

        prompt += (
            "We are interested in giving feedback to the predictions from the "
            f"language model for tasks: {task_names_str} for this conversation. "
            "Specifically, give feedback to the following span of text:\n\n"
            f"<VARIABLE>\n{pred_values_str}\n</VARIABLE>\n\n"
            "Given the above evaluation, describe how the predictions could be improved "
            "to improve the <OBJECTIVE_FUNCTION>. "
            "For each task, if the prediction is correct, describe why it is correct. "
            "If incorrect, describe specifically what went wrong and what the correct prediction "
            "should look like. Be concise."
        )

        return prompt