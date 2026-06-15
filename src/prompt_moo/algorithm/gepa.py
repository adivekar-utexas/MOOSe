"""Search tree for GEPA (Genetic-Pareto) Algorithm.

Each node holds a prompt variant, its per-instance per-objective predictions,
and ancestry links for building the genetic search tree.

The tree enforces Pareto-based domination: a new candidate is only admitted if
its per-objective metric vector is not strictly dominated by any existing node.

Implementation notes (updated):
- Metric computation + optimization direction are delegated to the Metric
  classes (prompt_moo.metrics.Metric). This module does not maintain a separate
  metric registry or per-objective domination direction. Dominance checks are
  done in normalized space where higher is always better via
  Metric.normalized_score.
- Pareto archive maintenance: when a new (non-dominated) candidate is admitted,
  any existing nodes that become strictly dominated by the new node are removed
  from the tree.

Inputs / shapes:
- predictions: per-instance per-objective predictions
  shape (n_samples, n_objectives)
- ground_truth: per-instance per-objective ground-truth values
  shape (n_samples, n_objectives)
- metric_classes: list of Metric subclasses, one per objective (length
  n_objectives). Objective j uses metric_classes[j] to compute and normalize
  its score.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
from morphic import Typed, validate
from pydantic import Field, PrivateAttr

from ..prompt_template import PromptTemplate
from ..metrics import Metric  # <- your Metric base class / Registry


class GEPANode(Typed):
    """A single node in the GEPA search tree.

    Attributes:
        node_id: Unique identifier within the tree.
        prompt_template: The full prompt (skeleton + instruction) for this candidate.
        depth: Depth in the tree (root = 0).
        metadata: Optional arbitrary key-value data attached to this node.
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
        if predictions is not None:
            if not isinstance(predictions, np.ndarray):
                predictions = np.asarray(predictions)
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
        # Remove by identity
        self._children = [c for c in self._children if c is not node]

    def __repr__(self) -> str:
        return (
            f"GEPANode(id={self.node_id}, depth={self.depth}, "
            f"n_children={len(self._children)})"
        )


class GEPAParetoFrontier(Typed):
    """
    Maintains a set of non-dominated nodes (a Pareto frontier) derived from a
    GEPASearchTree.

    Purpose
    -------
    - The GEPASearchTree keeps *all* admitted nodes (including dominated ones)
      to preserve genealogy and search history.
    - The GEPAParetoFrontier keeps only the current set of non-dominated nodes.
      Nodes may be removed from the frontier (when dominated by a newer node)
      without being deleted from the search tree.

    Sampling
    --------
    The frontier is intended to be sampled for mutation/mixing. Each node's
    sampling probability is proportional to a per-node win count computed over
    validation samples:

        p(node) = win_count(node) / sum_i win_count(i)

    Win counts are computed by evaluating a per-sample notion of "correctness"
    using a user-provided callback (see correct_fn below). For example, if a
    node is correct for 4 out of 5 samples, its win_count is 4.

    Parameters
    ----------
    correct_fn : callable
        Function with signature:
            correct_fn(*, predictions: np.ndarray, ground_truth: np.ndarray) -> np.ndarray
        returning a boolean array of shape (n_samples,) where True indicates
        the node is "correct" on that sample.

        This is intentionally user-defined because "correctness" depends on
        the objective/task (exact match, off-by-k, thresholded regression, etc.).
    """

    correct_fn: Any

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
        """Update frontier given a newly admitted candidate.

        - If the candidate is dominated by any current frontier node, it is not
          added to the frontier (but remains in the search tree).
        - Otherwise, it is added and any frontier nodes dominated by it are
          removed from the frontier (but remain in the search tree).

        Args:
            candidate: Newly admitted node from the search tree.
            candidate_vec: Candidate metric vector in normalized space.
            existing_vecs: Mapping from node_id -> normalized metric vector for
                all current frontier nodes.
            ground_truth: Ground-truth matrix (n_samples, n_objectives) used by
                correct_fn for win counting.

        Returns:
            True if candidate was added to frontier, False otherwise.
        """
        # Reject if dominated by any frontier node
        for n in self._nodes:
            vec = existing_vecs[n.node_id]
            if bool(np.all(vec >= candidate_vec) and np.any(vec > candidate_vec)):
                return False

        # Remove any frontier nodes dominated by the candidate
        survivors: List[GEPANode] = []
        for n in self._nodes:
            vec = existing_vecs[n.node_id]
            dominated_by_candidate = bool(
                np.all(candidate_vec >= vec) and np.any(candidate_vec > vec)
            )
            if not dominated_by_candidate:
                survivors.append(n)
            else:
                self._win_counts.pop(n.node_id, None)
        self._nodes = survivors

        # Add candidate
        self._nodes.append(candidate)

        # Compute / store win count
        correct_mask = self.correct_fn(
            predictions=candidate.predictions, ground_truth=ground_truth
        )
        self._win_counts[candidate.node_id] = int(np.sum(correct_mask))
        return True

    def sample(self) -> Optional[GEPANode]:
        """Sample a frontier node proportional to its win count."""
        if not self._nodes:
            return None
        weights = np.array([self.win_count(n) for n in self._nodes], dtype=np.float64)
        total = float(weights.sum())
        if total <= 0:
            return self._nodes[0]
        probs = weights / total
        rng = np.random.default_rng()
        idx = int(rng.choice(len(self._nodes), p=probs))
        return self._nodes[idx]


class GEPASearchTree(Typed):
    """
    Search tree for GEPA that enforces Pareto domination.

    Parameters
    ----------
    metric_classes : List[type[Metric]]
        Metric subclass per objective (length n_objectives). Each Metric is the
        single source of truth for:
          - optimization direction (maximize/minimize)
          - how to compute the metric from y_true/y_pred
        Dominance is computed in normalized space (Metric.normalized_score),
        so higher is always better for comparisons.

    ground_truth : Optional[np.ndarray]
        Optional ground-truth matrix used to compute true metric values.
        Expected shape:
          - (n_samples, n_objectives)
        Note: ground_truth is accepted during initialization via pre_initialize
        (it is popped from the init dict and stored as a private attribute
        _ground_truth). You may also set it later via set_ground_truth().
    """

    # List of Metric subclasses, one per objective.
    metric_classes: List[type[Metric]]

    _ground_truth: Optional[np.ndarray] = PrivateAttr(default=None)
    _nodes: List[GEPANode] = PrivateAttr(default_factory=list)
    _root: Optional[GEPANode] = PrivateAttr(default=None)
    _next_id: int = PrivateAttr(default=0)
    _frontier: Optional[GEPAParetoFrontier] = PrivateAttr(default=None)

    @classmethod
    def pre_initialize(cls, data: dict) -> None:
        # Accept ground_truth during init but store privately
        ground_truth = data.pop("ground_truth", None)
        if ground_truth is not None:
            if not isinstance(ground_truth, np.ndarray):
                ground_truth = np.asarray(ground_truth)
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
            ground_truth = np.asarray(ground_truth)
        self._ground_truth = ground_truth

    def attach_frontier(self, frontier: GEPAParetoFrontier) -> None:
        """Attach a GEPAParetoFrontier tracker to this tree (optional)."""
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
        return node

    @validate
    def try_add_candidate(
        self,
        prompt_template: PromptTemplate,
        predictions: np.ndarray,
        parent: Optional[GEPANode] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[GEPANode]:
        """Try to add a candidate node to the tree.

        If the candidate's per-objective metric vector is dominated by any
        existing node, it is **rejected** and ``None`` is returned.
        Otherwise the node is added (under *parent* if given) and returned.

        Note: Pareto-frontier tracking is handled by an optional
        GEPAParetoFrontier instance. The search tree itself does NOT delete
        dominated nodes; it keeps all admitted nodes for genealogy/history.

        Args:
            prompt_template: The PromptTemplate of the candidate.
            predictions: Per-instance per-objective predictions
                ``(n_samples, n_objectives)``.
            parent: The parent node. If ``None``, the node is added as an
                orphan (not linked to any parent).
            metadata: Optional extra data attached to the node.

        Returns:
            The newly created ``GEPANode``, or ``None`` if dominated.
        """

        if parent is not None and parent not in self._nodes:
            raise ValueError("Parent node is not in this tree")

        cand_vec = self._compute_normalized_metric_vector(predictions)

        # Reject if any existing node dominates the candidate
        for existing in self._nodes:
            ex_vec = self._compute_normalized_metric_vector(existing.predictions)
            if self._dominates(ex_vec, cand_vec):
                return None

        # Create node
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

        # Update attached Pareto frontier tracker (if present).
        # This may remove older nodes from the frontier, but will NOT delete
        # them from the search tree.
        if self._frontier is not None:
            existing_vecs = {
                n.node_id: self._compute_normalized_metric_vector(n.predictions)
                for n in self._frontier.nodes
            }
            # _frontier will also compute win counts for sampling.
            if self._ground_truth is None:
                raise ValueError(
                    "ground_truth must be set before updating Pareto frontier"
                )
            self._frontier.update_with_candidate(
                candidate=node,
                candidate_vec=cand_vec,
                existing_vecs=existing_vecs,
                ground_truth=self._ground_truth,
            )

        return node

    @validate
    def metric_vector(self, node: GEPANode) -> np.ndarray:
        """Compute the normalized per-objective metric vector for *node*.

        Normalized means: higher is always better (via Metric.normalized_score),
        which allows plain elementwise comparisons for dominance.
        """
        return self._compute_normalized_metric_vector(node.predictions)

    @validate
    def all_metric_vectors(self) -> np.ndarray:
        """Return normalized per-objective metric vectors for every node.

        Shape: ``(n_nodes, n_objectives)``.
        """
        if not self._nodes:
            return np.zeros((0, len(self.metric_classes)), dtype=np.float64)
        return np.stack([self.metric_vector(n) for n in self._nodes])

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _dominates(self, a: np.ndarray, b: np.ndarray) -> bool:
        """Return True if candidate A strictly dominates candidate B.

        Domination means: for every objective, A is at least as good as B, and
        strictly better on at least one objective.

        This function assumes a and b are already in normalized space where
        higher is always better for every objective.
        """
        return bool(np.all(a >= b) and np.any(a > b))

    def _compute_normalized_metric_vector(self, predictions: np.ndarray) -> np.ndarray:
        """Compute normalized per-objective metric vector from *predictions*.

        If ground truth is available, computes each objective's Metric via
        metric_classes[j].compute(y_true, y_pred), then converts to normalized
        direction-aware scores via Metric.normalized_score (so higher is always
        better).

        Expected input shapes:
          - predictions: (n_samples, n_objectives)
          - ground_truth: (n_samples, n_objectives)
        """

        if not isinstance(predictions, np.ndarray):
            predictions = np.asarray(predictions)

        if predictions.ndim != 2:
            raise ValueError(
                f"predictions must be 2D (n_samples, n_objectives), got shape={predictions.shape}"
            )

        n_objectives = predictions.shape[1]
        if len(self.metric_classes) != n_objectives:
            raise ValueError(
                f"metric_classes length {len(self.metric_classes)} != n_objectives {n_objectives}"
            )

        if self._ground_truth is None:
            raise ValueError(
                "ground_truth must be set to compute metric vectors via Metric.compute()"
            )

        gt = self._ground_truth
        if not isinstance(gt, np.ndarray):
            gt = np.asarray(gt)

        if gt.shape != predictions.shape:
            raise ValueError(
                f"ground_truth shape {gt.shape} must match predictions shape {predictions.shape}"
            )

        norm_scores: List[float] = []
        for j, metric_cls in enumerate(self.metric_classes):
            value = metric_cls.compute(
                y_true=list(gt[:, j]),
                y_pred=list(predictions[:, j]),
            )
            metric_obj = metric_cls(value=value)
            norm_scores.append(float(metric_obj.normalized_score))

        return np.asarray(norm_scores, dtype=np.float64)