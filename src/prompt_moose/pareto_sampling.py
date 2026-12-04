"""Hypervolume of randomly sampled fixed-size groups of Pareto-front prompts.

Groups are sampled only from the exact non-dominated set of the evaluated
prompts. All objectives are maximized: a minimize metric (for example ``mae``)
enters as its negated value, exactly like ``Metric.normalized_score``. The
reference point uses the same orientation, one value per ``(task, metric)``
objective.
"""
import itertools
import math
import random
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type

import numpy as np
import pandas as pd
from morphic.typed import format_exception_msg


def objective_names(tasks: Sequence[str], metrics: Sequence[str]) -> List[str]:
    """Objective labels in task-major order, e.g. ``["rating:accuracy"]``."""
    return [f"{task}:{metric}" for task in tasks for metric in metrics]


def objective_vector(scores: Dict[str, Dict[str, Any]], tasks: Sequence[str],
                     metrics: Sequence[str]) -> Optional[List[float]]:
    """Maximize-oriented objective values, or None when any value is missing."""
    from .metrics import Metric

    vector: List[float] = []
    for task in tasks:
        for metric in metrics:
            value = scores[task][metric]["value"]
            if value is None:
                return None
            direction = Metric.get_subclass(metric).optimization_direction
            vector.append(float(value) if direction == "maximize" else -float(value))
    return vector


def derived_reference_point(*, tasks: Sequence[str], metrics: Sequence[str],
                            task_value_ranges: Optional[Dict[str, Optional[Tuple[float, float]]]] = None,
                            ) -> np.ndarray:
    """Maximize-oriented reference point from each objective's worst attainable value.

    A maximize metric contributes its worst raw value. A minimize metric
    contributes the negation of its worst raw value, because its objective is
    ``-value``. Every attainable point is therefore at or above the reference,
    so a dominated hypervolume is positive whenever the points differ.

    Args:
        tasks: Task names, in objective order.
        metrics: Metric names forming one objective per task.
        task_value_ranges: ``(min, max)`` label range per task; required by
            range-dependent metrics such as ``mae``.

    Returns:
        One reference value per ``(task, metric)`` objective.

    Raises:
        ValueError: If a metric defines no worst value, or a range-dependent
            metric has no task range to derive it from.
    """
    from .metrics import Metric

    reference: List[float] = []
    for task in tasks:
        for metric in metrics:
            metric_cls: Type[Metric] = Metric.get_subclass(metric)
            value_range = None if task_value_ranges is None else task_value_ranges.get(task)
            try:
                worst: float = metric_cls.worst_value(value_range=value_range)
            except (NotImplementedError, ValueError) as e:
                raise ValueError(
                    f"Cannot derive a reference point for objective {task}:{metric}: {metric} needs the "
                    f"task's (min, max) label range. Set min_val/max_val on that task's output_spec, or pass "
                    f"eval.pareto.reference_point explicitly.\n{format_exception_msg(e)}"
                ) from e
            reference.append(worst if metric_cls.optimization_direction == "maximize" else -worst)
    return np.asarray(reference, dtype=float)


def non_dominated_indices(points: np.ndarray) -> List[int]:
    """Exact rank-0 Pareto front of maximize-oriented *points*, in input order.

    Compares every pair of rows (N^2): row i is dominated when some row j is
    at least as good on every objective and strictly better on one. Rows with
    identical objective vectors do not dominate each other, so all are kept.
    """
    if points.shape[0] == 0:
        return []
    at_least = (points[:, None, :] >= points[None, :, :]).all(axis=-1)
    better = (points[:, None, :] > points[None, :, :]).any(axis=-1)
    dominated = (at_least & better).any(axis=0)
    return np.flatnonzero(~dominated).tolist()


def hypervolume(points: np.ndarray, reference: np.ndarray) -> float:
    """Dominated hypervolume of maximize-oriented *points* against *reference*.

    Points worse than the reference are clipped onto it, contributing nothing.
    """
    from pymoo.indicators.hv import HV

    if points.shape[0] == 0:
        return 0.0
    return float(HV(ref_point=-reference).do(np.minimum(-points, -reference)))


def _unrank_combination(rank: int, n: int, k: int) -> Tuple[int, ...]:
    """The *rank*-th k-combination of range(n) in lexicographic order."""
    combination: List[int] = []
    start = 0
    for remaining in range(k, 0, -1):
        for value in range(start, n):
            count = math.comb(n - value - 1, remaining - 1)
            if rank < count:
                combination.append(value)
                start = value + 1
                break
            rank -= count
    return tuple(combination)


def sample_combinations(n: int, k: int, count: int, seed: int) -> List[Tuple[int, ...]]:
    """Up to *count* distinct k-combinations of range(n), sampled deterministically.

    When at most *count* combinations exist, all of them are returned.
    """
    total = math.comb(n, k)
    if total <= count:
        return list(itertools.combinations(range(n), k))
    rng = random.Random(seed)
    if total <= sys.maxsize:
        return [_unrank_combination(rank, n, k) for rank in rng.sample(range(total), count)]
    seen = set()
    combinations: List[Tuple[int, ...]] = []
    while len(combinations) < count:
        combination = tuple(sorted(rng.sample(range(n), k)))
        if combination not in seen:
            seen.add(combination)
            combinations.append(combination)
    return combinations


def sample_pareto_groups(entries: Sequence[Dict[str, Any]], *, pareto_sample_size: int,
                         max_sampled_combinations: int, metrics: Sequence[str],
                         reference_point: Optional[Sequence[float]], seed: int,
                         task_value_ranges: Optional[Dict[str, Optional[Tuple[float, float]]]] = None,
                         ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Sample prompt groups from the exact Pareto front and compute each group's hypervolume.

    Args:
        entries: Evaluated prompts as ``{"prompt_id", "eval_path", "metrics"}``,
            where metrics maps task -> metric -> ``{"value", ...}``.
        pareto_sample_size: Group size; clamped to the Pareto-front size.
        max_sampled_combinations: Maximum number of distinct groups.
        metrics: Metric names forming objectives for every task.
        reference_point: Maximize-oriented reference point, one value per
            objective. ``None`` derives it from each metric's worst attainable
            value; range-dependent metrics such as ``mae`` then need
            ``task_value_ranges``.
        seed: Deterministic group-sampling seed.
        task_value_ranges: ``(min, max)`` label range per task, used only when
            ``reference_point`` is ``None``.

    Returns:
        (frame, info): one row per group with ``sample_id``, ``prompt_ids``,
        ``hv``, ``objectives`` and ``reference_point``; info describes the
        sampling, the Pareto front (``pareto_front``) and the objective vector
        of every usable prompt.

    Raises:
        ValueError: If no prompt has every objective value, tasks differ, or
            the reference point length differs from the objective count.
    """
    if len(entries) == 0:
        raise ValueError("Pareto sampling requires at least one evaluated prompt")
    tasks = list(entries[0]["metrics"])
    names = objective_names(tasks, metrics)
    usable: List[Dict[str, Any]] = []
    skipped: List[str] = []
    for entry in entries:
        if list(entry["metrics"]) != tasks:
            raise ValueError("All evaluated prompts must share the same tasks for Pareto sampling")
        vector = objective_vector(entry["metrics"], tasks, metrics)
        if vector is None:
            skipped.append(entry["prompt_id"])
        else:
            usable.append({**entry, "objectives": vector})
    if len(usable) == 0:
        raise ValueError("No evaluated prompt has a value for every Pareto objective")
    reference = (
        derived_reference_point(tasks=tasks, metrics=metrics, task_value_ranges=task_value_ranges)
        if reference_point is None
        else np.asarray(reference_point, dtype=float)
    )
    if reference.shape != (len(names),):
        raise ValueError(f"eval.pareto.reference_point has length {reference.size}, expected {len(names)} "
                         f"(one value per objective: {', '.join(names)})")
    all_points = np.asarray([entry["objectives"] for entry in usable], dtype=float)
    front_indices = non_dominated_indices(all_points)
    front = [usable[i] for i in front_indices]
    points = all_points[front_indices]
    size = min(pareto_sample_size, len(front))
    rows = []
    for sample_id, combination in enumerate(
            sample_combinations(len(front), size, max_sampled_combinations, seed), start=1):
        rows.append({
            "sample_id": sample_id,
            "prompt_ids": {"prompts": [{"id": front[i]["prompt_id"], "eval-path": front[i]["eval_path"]}
                                       for i in combination]},
            "hv": hypervolume(points[list(combination)], reference),
            "objectives": names,
            "reference_point": reference.tolist(),
        })
    frame = pd.DataFrame(rows)
    info = {"pareto_sample_size": size, "pool_size": len(usable), "front_size": len(front),
            "pareto_front": [{"prompt_id": entry["prompt_id"], "objectives": entry["objectives"]}
                             for entry in front],
            "skipped": skipped,
            "objectives": names, "reference_point": reference.tolist(),
            "prompt_objectives": {entry["prompt_id"]: entry["objectives"] for entry in usable}}
    return frame, info
