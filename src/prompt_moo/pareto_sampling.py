"""Hypervolume of randomly sampled fixed-size groups of evaluated prompts.

All objectives are maximized: a minimize metric (for example ``mae``) enters
as its negated value, exactly like ``Metric.normalized_score``. The reference
point uses the same orientation, one value per ``(task, metric)`` objective.
"""
import itertools
import math
import random
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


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
                         ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Sample prompt groups and compute each group's hypervolume.

    Args:
        entries: Evaluated prompts as ``{"prompt_id", "eval_path", "metrics"}``,
            where metrics maps task -> metric -> ``{"value", ...}``.
        pareto_sample_size: Group size; clamped to the number of usable prompts.
        max_sampled_combinations: Maximum number of distinct groups.
        metrics: Metric names forming objectives for every task.
        reference_point: Maximize-oriented reference point, one value per
            objective; None uses zeros.
        seed: Deterministic group-sampling seed.

    Returns:
        (frame, info): one row per group with ``sample_id``, ``prompt_ids``,
        ``hv``, ``objectives`` and ``reference_point``; info describes the
        sampling and the objective vector of every usable prompt.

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
    reference = np.zeros(len(names)) if reference_point is None else np.asarray(reference_point, dtype=float)
    if reference.shape != (len(names),):
        raise ValueError(f"eval.pareto.reference_point has length {reference.size}, expected {len(names)} "
                         f"(one value per objective: {', '.join(names)})")
    size = min(pareto_sample_size, len(usable))
    points = np.asarray([entry["objectives"] for entry in usable], dtype=float)
    rows = []
    for sample_id, combination in enumerate(
            sample_combinations(len(usable), size, max_sampled_combinations, seed), start=1):
        rows.append({
            "sample_id": sample_id,
            "prompt_ids": {"prompts": [{"id": usable[i]["prompt_id"], "eval-path": usable[i]["eval_path"]}
                                       for i in combination]},
            "hv": hypervolume(points[list(combination)], reference),
            "objectives": names,
            "reference_point": reference.tolist(),
        })
    frame = pd.DataFrame(rows)
    info = {"pareto_sample_size": size, "pool_size": len(usable), "skipped": skipped,
            "objectives": names, "reference_point": reference.tolist(),
            "prompt_objectives": {entry["prompt_id"]: entry["objectives"] for entry in usable}}
    return frame, info
