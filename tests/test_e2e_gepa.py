"""End-to-end test for GEPA multi-task strategy configurations.

GEPA reuses the same per-stage task-strategy knobs as TextGrad (Loss ->
Gradient -> Optimizer), exposed on GEPAMutator. The constraint is identical:
once a stage combines tasks, all downstream stages must also combine.

Valid configurations::

    Config   Loss          Gradient      Optimizer
    ------   -----------   -----------   -----------
    SSS      separate      separate      separate
    SSC      separate      separate      combine       [default]
    SCC      separate      combine       combine
    CCC      combine       combine       combine

Unlike the linear algorithms, GEPA runs a mutation-only Genetic-Pareto loop:
each step samples a parent from the Pareto frontier, mutates it, scores it on a
fixed universal eval batch, and admits it if non-dominated. GEPA is driven via
the SAME entry point as the other algorithms (algo.train(...)); it does NOT use
train_batch_fn / eval_batch_fn.

This test runs all 4 valid configs with real LLM calls (max_budget=3, batch=2,
4 SummEval tasks) and dumps a markdown report of the resulting Pareto frontier.
Reports are written to:

    tests/e2e_outputs/gepa_modes/{SSS,SSC,SCC,CCC}/gepa_{config}_frontier.md

Configuration via environment variables::

    E2E_LLM_FAMILY      LLM family key (default: DeepSeek)
    E2E_GEPA_METRIC     Metric subclass name used per objective for Pareto
                        dominance (default: SpearmanCorrelation). Must match a
                        class returned by prompt_moo.metrics.Metric.subclasses().

Usage::

    pytest tests/test_e2e_gepa.py -s -v --timeout=900
    pytest tests/test_e2e_gepa.py -s -v --timeout=900 -k "SSS"

Requires OPENROUTER_API_KEY in .env.

See also:
    - tests/test_e2e_textgrad_modes.py for the linear-algorithm analogue.
    - src/prompt_moo/algorithm/gepa.py for the GEPA class and GEPAMutator.
"""

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, List, Tuple

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "expt"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tests.conftest import skip_no_api_key

MAX_BUDGET = 3
BATCH_SIZE = 2
EVAL_EVERY = 99999
LLM_FAMILY = os.environ.get("E2E_LLM_FAMILY", "DeepSeek")
# NOTE: confirm this matches a real Metric subclass __name__ in your codebase.
METRIC_NAME = os.environ.get("E2E_GEPA_METRIC", "SpearmanCorrelation")
OUTPUT_BASE = Path(__file__).parent / "e2e_outputs" / "gepa_modes"

VALID_CONFIGS: List[Tuple[str, str, str, str]] = [
    ("SSS", "separate_tasks", "separate_tasks", "separate_tasks"),
    ("SSC", "separate_tasks", "separate_tasks", "combine_all_tasks"),
    ("SCC", "separate_tasks", "combine_all_tasks", "combine_all_tasks"),
    ("CCC", "combine_all_tasks", "combine_all_tasks", "combine_all_tasks"),
]


def _resolve_metric_classes(*, tasks: List[Any], metric_name: str) -> List[type]:
    """Resolve one Metric subclass per objective (same metric for all columns)."""
    from prompt_moo.metrics import Metric

    by_name = {m.__name__: m for m in Metric.subclasses()}
    if metric_name not in by_name:
        raise ValueError(
            f"Unknown metric {metric_name!r}. "
            f"Available: {sorted(by_name.keys())}"
        )
    return [by_name[metric_name] for _ in tasks]


def _build_gepa_report(*, config_name: str, results: dict, tree: Any) -> str:
    """Dump the resulting Pareto frontier + best prompt into markdown."""
    lines: List[str] = []

    final_prompt = results["final_prompt"]
    lines.append("## Final (best) prompt instructions")
    lines.append("")
    lines.append("```json")
    lines.append(
        json.dumps(getattr(final_prompt, "instruction", {}), indent=2, default=str)
    )
    lines.append("```")
    lines.append("")

    frontier_nodes = results["frontier_nodes"]
    lines.append(f"## Pareto frontier ({len(frontier_nodes)} nodes)")
    lines.append("")
    for node in frontier_nodes:
        vec = tree.metric_vector(node).tolist()
        lines.append(f"### Node {node.node_id} (depth={node.depth})")
        lines.append(f"- normalized metric vector: `{vec}`")
        lines.append(f"- parent: `{node.parent.node_id if node.parent else None}`")
        lines.append("```json")
        lines.append(json.dumps(node.prompt_template.instruction, indent=2, default=str))
        lines.append("```")
        lines.append("")

    lines.append(f"## Admitted nodes this run: {len(results['admitted_nodes'])}")
    lines.append("")
    for node in results["admitted_nodes"]:
        meta = node.metadata or {}
        lines.append(
            f"- node {node.node_id} (step={meta.get('step')}, "
            f"parent={meta.get('parent_id')})"
        )
    lines.append("")
    return "\n".join(lines)


def _register_llm_pricing(*, llm_family: str) -> None:
    """Register custom per-token pricing so SlowBurn can track costs.

    Some models (e.g. openai/deepseek-v4-flash) are not in litellm's pricing
    database, which makes SlowBurn raise ModelNotFoundError. Register the
    pricing declared in runner.LLM_CONFIGS for the active family before any
    LLM is constructed.
    """
    import litellm
    from runner import LLM_CONFIGS

    llm_cfg = LLM_CONFIGS[llm_family]
    for k in ("task_model", "loss_model", "gradient_model", "optimizer_model"):
        m = llm_cfg[k]
        litellm.register_model(
            {
                m["name"]: {
                    # "litellm_provider": "openai",  # optional
                    "input_cost_per_token": m["input_cost_per_token"],
                    "output_cost_per_token": m["output_cost_per_token"],
                }
            }
        )


def _run_one_config(
    *,
    config_name: str,
    loss_strategy: str,
    gradient_strategy: str,
    optimizer_strategy: str,
    api_key: str,
    dataset: Any,
    tasks: List[Any],
) -> str:
    """Run GEPA with one strategy config via algo.train(); return artifact path."""
    from runner import (
        create_gradient_llm,
        create_loss_llm,
        create_optimizer_llm,
        create_task_llm,
        get_initial_prompt,
        get_task_losses,
    )
    from prompt_moo.algorithm.gepa import (
        GEPA,
        GEPAMutator,
        GEPAParetoFrontier,
        GEPASearchTree,
        default_accuracy_correct_fn,
    )
    from prompt_moo.config import temp_config

    output_dir = str(OUTPUT_BASE / config_name / "run")
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    # Register pricing for unknown models before constructing any LLM.
    _register_llm_pricing(llm_family=LLM_FAMILY)

    with temp_config(substep_delay=1.0, verbosity=2):
        initial_prompt = get_initial_prompt(dataset=dataset, tasks=tasks)

        task_llm = create_task_llm(llm=LLM_FAMILY)
        optimizer_llm = create_optimizer_llm(llm=LLM_FAMILY)
        gradient_llm = create_gradient_llm(llm=LLM_FAMILY)
        loss_llm = create_loss_llm(llm=LLM_FAMILY)

        # Per-task numeric metric config consumed by GEPALossComputer.
        task_losses = get_task_losses(dataset=dataset, tasks=tasks)
        loss_functions = {
            tn: {"metric": metric, "use_textual": True}
            for tn, metric in task_losses.items()
        }

        try:
            mutator = GEPAMutator(
                task_predictor={"name": "standard"},
                loss_computer={"name": "gepa"},
                gradient_computer={"name": "gepa"},
                prompt_optimizer={"name": "gepa"},
                task_llm=task_llm,
                loss_llm=loss_llm,
                gradient_llm=gradient_llm,
                optimizer_llm=optimizer_llm,
                tasks=tasks,
                verbosity=2,
                loss_batch_size=1,
                gradient_batch_size=1,
                loss_task_strategy=loss_strategy,
                gradient_task_strategy=gradient_strategy,
                optimizer_task_strategy=optimizer_strategy,
                loss_functions=loss_functions,
            )

            tree = GEPASearchTree(
                metric_classes=_resolve_metric_classes(
                    tasks=tasks, metric_name=METRIC_NAME
                ),
            )
            frontier = GEPAParetoFrontier(correct_fn=default_accuracy_correct_fn)

            algo = GEPA(
                task_predictor={"name": "standard"},
                loss_computer={"name": "gepa"},
                gradient_computer={"name": "gepa"},
                prompt_optimizer={"name": "gepa"},
                task_llm=task_llm,
                loss_llm=loss_llm,
                gradient_llm=gradient_llm,
                optimizer_llm=optimizer_llm,
                tasks=tasks,
                tree=tree,
                frontier=frontier,
                mutator=mutator,
                max_budget=MAX_BUDGET,
                batch_size=BATCH_SIZE,
                eval_every=EVAL_EVERY,
                name=f"gepa_modes_{config_name}",
                verbosity=2,
            )

            # Same entry point as every other algorithm.
            results = algo.train(
                dataset=dataset,
                initial_prompt=initial_prompt,
                output_dir=output_dir,
            )

            report = _build_gepa_report(
                config_name=config_name, results=results, tree=tree
            )
            header = (
                f"# GEPA Mode: {config_name}\n\n"
                f"- loss_task_strategy: `{loss_strategy}`\n"
                f"- gradient_task_strategy: `{gradient_strategy}`\n"
                f"- optimizer_task_strategy: `{optimizer_strategy}`\n"
                f"- max_budget: {MAX_BUDGET}, batch_size: {BATCH_SIZE}\n"
                f"- dominance metric: `{METRIC_NAME}`\n"
                f"- tasks: {', '.join(t.task_name for t in tasks)}\n\n"
            )
            md_path = OUTPUT_BASE / config_name / f"gepa_{config_name}_frontier.md"
            md_path.write_text(header + report)
            print(f"\n  Artifact: {md_path}")
            return str(md_path)
        finally:
            task_llm.stop()
            optimizer_llm.stop()
            gradient_llm.stop()
            loss_llm.stop()


@skip_no_api_key
class TestGEPAModes:
    """Run all 4 valid GEPA multi-task strategy configs."""

    @pytest.fixture(scope="class")
    def api_key(self):
        key = os.environ.get("OPENROUTER_API_KEY")
        if key is None or len(key) == 0:
            pytest.skip("OPENROUTER_API_KEY not set")
        return key

    @pytest.fixture(scope="class")
    def summeval_dataset(self):
        from dataset import SummEval

        return SummEval(data_dir="expt")

    @pytest.mark.timeout(900)
    @pytest.mark.parametrize(
        "config_name,loss_s,grad_s,opt_s",
        VALID_CONFIGS,
        ids=[c[0] for c in VALID_CONFIGS],
    )
    def test_gepa_mode(
        self, config_name, loss_s, grad_s, opt_s, api_key, summeval_dataset
    ):
        tasks = summeval_dataset.tasks
        print(f"\n{'#' * 60}")
        print(f"  GEPA config: {config_name} (L={loss_s}, G={grad_s}, O={opt_s})")
        print(f"{'#' * 60}")

        md_path = _run_one_config(
            config_name=config_name,
            loss_strategy=loss_s,
            gradient_strategy=grad_s,
            optimizer_strategy=opt_s,
            api_key=api_key,
            dataset=summeval_dataset,
            tasks=tasks,
        )

        assert os.path.exists(md_path)
        content = Path(md_path).read_text()
        assert len(content) > 100
        assert "## Final (best) prompt instructions" in content
        assert "## Pareto frontier" in content
        # Root is always seeded, so the frontier is never empty.
        assert "Node 0" in content
        print(f"  PASSED: {config_name}")