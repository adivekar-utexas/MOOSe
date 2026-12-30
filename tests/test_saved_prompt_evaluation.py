"""Offline regression coverage for decoupled evaluation and portable run artifacts."""
import ast
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from prompt_moose import OPRO, SingleRunContext, temp_config
from prompt_moose.data_structures import Task
reconstruction_settings = SingleRunContext.reconstruction_settings
safe_model_config = SingleRunContext.safe_model_config
from prompt_moose.observability import ObservabilityManager
from prompt_moose.prompt_artifacts import prompt_artifact_path, read_saved_prompt
from prompt_moose.prompt_template import PromptTemplate
from prompt_moose.runtime_config import DatasetConfig


class Pool:
    _prompt_suffix = ""

    def __init__(self, optimizer=False):
        self.optimizer = optimizer
        self.calls = 0
        self.stopped = False

    def call_llm_batch(self, *, prompts, **kwargs):
        self.calls += 1
        answer = '{"instructions": {"rating": "Improved"}}' if self.optimizer else '{"rating": 1}'
        kwargs_outer = kwargs
        class Future:
            def result(self, **kwargs):
                validator = kwargs_outer.get("validator")
                return [validator(answer) if validator else answer] * len(prompts)
        return Future()

    def stop(self):
        self.stopped = True


class DecisionPool:
    """Stamped decision-model pool (as LLMConfig.build() would return for JEV)."""

    def __init__(self, *, choice="yes"):
        self._moose_model_config = {"name": "typesafe/jev-latest", "api_key_name": "JEV_KEY"}
        self.choice = choice
        self.inputs = []
        self.questions = []
        self.stopped = False

    def call_decision_batch(self, inputs, *, questions, **kwargs):
        from litellm.types.decisions import OpenAIDecisionResponse
        self.inputs.extend(inputs)
        self.questions.append(questions)
        answer = {"type": "choice", "name": "rating", "choice": self.choice, "confidence": 0.9,
                  "probabilities": [{"value": "no", "probability": 0.1 if self.choice == "yes" else 0.9},
                                    {"value": "yes", "probability": 0.9 if self.choice == "yes" else 0.1}]}
        usage = {"input_tokens": 1, "output_tokens": 0, "total_tokens": 1}
        responses = [OpenAIDecisionResponse(model="jev-latest", answers=[answer], usage=usage) for _ in inputs]
        class Future:
            def result(self, **kwargs):
                return responses
        return Future()

    def stop(self):
        self.stopped = True


def fixture_data(root):
    train, test = root / "train.csv", root / "test.csv"
    pd.DataFrame({"text": ["training", "training2", "validation"], "label": [1, 0, 1]}).to_csv(train, index=False)
    pd.DataFrame({"text": ["heldout", "heldout2"], "label": [1, 1]}).to_csv(test, index=False)
    config = DatasetConfig(name="saved", path={"train": str(train), "test": str(test)},
                           format="csv", val_size=1, tasks={"rating": {
                               "task_name": "rating", "task_description": "Rate", "gt_col": "label",
                               "output_spec": {"type": "ordinal_int", "min_val": 0, "max_val": 1}}})
    task = Task(task_name="rating", task_description="Rate", task_instruction="Initial", gt_col="label")
    prompt = PromptTemplate(tasks=[task], prefix="Static", skeleton="Return JSON",
                            instruction={"rating": "Initial"}, input_col_labels={"text": "Text"},
                            task_output_formats={"rating": "0|1"}, task_output_mappings={"rating": {"no": 0, "yes": 1}})
    return config.build(), task, prompt


def test_training_never_reads_test_and_preserves_selection(tmp_path, monkeypatch):
    dataset, task, prompt = fixture_data(tmp_path)
    def forbidden(*args, **kwargs):
        raise AssertionError("held-out evaluation called during training")
    monkeypatch.setattr(type(dataset), "test", forbidden)
    monkeypatch.setattr(OPRO, "evaluate", forbidden)
    pool = Pool()
    algo = OPRO(task_llm=pool, optimizer_llm=Pool(True), tasks=[task], steps=1,
                batch_size=2, name="decoupled", task_losses={"rating": "accuracy"},
                num_candidates=2, num_task_demonstrations=0, verbosity=0)
    run = tmp_path / "run"
    with temp_config(substep_delay=0, batch_invocation_timeout=10):
        result = algo.train(dataset, prompt, str(run))
    assert pool.calls == 3  # current prompt + two selection candidates
    assert len(algo.trajectory.get_topk()) >= 1
    assert result["final_prompt"].prefix == "Static"
    # Training only logs validation-set predictions, never held-out evaluation.
    assert not list(run.glob("eval_*")) and not list(run.glob("evals/*.parquet"))
    assert [p.name for p in run.glob("evals/*")] == ["val"]
    assert all(p.name.startswith("val_prompt_") for p in run.glob("evals/val/*"))
    summary = json.loads((run / "run_summary.json").read_text())
    assert summary["final_prompt_ids"]
    assert summary["steps_summary"][0]["has_evaluation"] is False
    initial = read_saved_prompt(run / summary["config"]["initial_prompt_artifact"])
    assert initial["generation_step"] == 0
    assert initial["task_output_mappings"] == prompt.task_output_mappings
    assert "heldout" not in initial["compiled_prompt"]
    assert len(list((run / "prompts").glob("*.yaml"))) == len(summary["prompts"])
    step = pd.read_parquet(run / "run_logs" / "step_0001.parquet").iloc[0]
    predictions = json.loads(step["predictions"])["predictions"]
    assert len(predictions) == 2
    raw_responses = [json.loads(prediction["raw_response"]) for prediction in predictions]
    assert all(response["raw_output"] == '{"rating": 1}' for response in raw_responses)
    assert all(response["answers"][0]["choice"] == "yes" for response in raw_responses)
    assert isinstance(step["meta_prompt_response"], str)


@pytest.mark.parametrize("print_metrics", [True, False])
def test_standalone_reconstructs_and_prints_directions(tmp_path, capsys, print_metrics):
    dataset, task, prompt = fixture_data(tmp_path)
    run = tmp_path / "run"
    observer = ObservabilityManager(output_dir=str(run), verbosity=0)
    observer.log_config({"evaluation_settings": reconstruction_settings(dataset, [task], None, {"name": "standard"})})
    saved_path = observer.save_prompt(prompt, step=0)
    ident = read_saved_prompt(run / saved_path)["prompt_id"]
    observer.save_prompt(prompt, step=3, final=True)
    assert len(list((run / "prompts").glob("*.yaml"))) == 1
    pool = Pool()
    result = SingleRunContext(run_dir=str(run)).evaluate_prompt(
        ident, ["accuracy", "mae"], task_llm=pool, print_metrics=print_metrics,
    )
    assert result["split"] == "test"
    assert set(result["predictions"]["inputs"].apply(lambda d: d["text"])) == {"heldout", "heldout2"}
    assert result["metrics"]["rating"]["accuracy"]["value"] == 1
    assert result["metrics"]["rating"]["mae"]["direction"] == "minimize"
    raw_responses = [json.loads(response) for response in result["predictions"]["raw_response"]]
    assert all(response["raw_output"] == '{"rating": 1}' for response in raw_responses)
    assert all(response["answers"][0]["choice"] == "yes" for response in raw_responses)
    persisted = pd.read_parquet(result["path"])
    assert persisted["raw_response"].tolist() == result["predictions"]["raw_response"].tolist()
    assert ("maximize" in capsys.readouterr().out) is print_metrics
    assert Path(result["path"]).name == f"eval_prompt_id_{ident}.parquet"
    assert not pool.stopped
    assert "compiled_prompt" not in PromptTemplate.load_artifact(str(run / saved_path)).model_dump()


def test_owned_model_reconstructed_and_stopped(tmp_path, monkeypatch):
    from prompt_moose.runtime_config import LLMConfig
    dataset, task, prompt = fixture_data(tmp_path)
    pool = Pool()
    pool._moose_model_config = {"name": "fake", "api_key_name": "TEST_MODEL_KEY"}
    observer = ObservabilityManager(output_dir=str(tmp_path / "run"), verbosity=0)
    observer.log_config({"evaluation_settings": reconstruction_settings(dataset, [task], pool, {"name": "standard"})})
    saved_path = observer.save_prompt(prompt, step=0)
    ident = read_saved_prompt(Path(observer.output_dir) / saved_path)["prompt_id"]
    built = []
    def build(self):
        built.append(self.api_key_name)
        return pool
    monkeypatch.setattr(LLMConfig, "build", build)
    SingleRunContext(run_dir=observer.output_dir).evaluate_prompt(ident, verbosity=0)
    assert built == ["TEST_MODEL_KEY"]
    assert pool.stopped


def test_fresh_process_evaluation(tmp_path):
    dataset, task, prompt = fixture_data(tmp_path)
    pool = Pool()
    pool._moose_model_config = {"name": "fake", "api_key_name": "FRESH_KEY"}
    observer = ObservabilityManager(output_dir=str(tmp_path / "run"), verbosity=0)
    observer.log_config({"evaluation_settings": reconstruction_settings(dataset, [task], pool, {"name": "standard"})})
    saved_path = observer.save_prompt(prompt, step=0)
    ident = read_saved_prompt(Path(observer.output_dir) / saved_path)["prompt_id"]
    code = '''
import sys
from prompt_moose import SingleRunContext
from prompt_moose.runtime_config import LLMConfig
from tests.test_saved_prompt_evaluation import Pool
LLMConfig.build = lambda self: Pool()
result = SingleRunContext(run_dir=sys.argv[1]).evaluate_prompt(sys.argv[2], ["accuracy", "mae"])
assert result["metrics"]["rating"]["accuracy"]["value"] == 1
'''
    process = subprocess.run([sys.executable, "-c", code, observer.output_dir, ident],
                             cwd=Path(__file__).parents[1], capture_output=True, text=True,
                             timeout=90)
    assert process.returncode == 0, process.stderr
    assert "minimize" in process.stdout
    assert Path(observer.output_dir, "evals", f"eval_prompt_id_{ident}.parquet").exists()


def _saved_run(tmp_path, *, task_llm, predictor_name):
    dataset, task, prompt = fixture_data(tmp_path)
    observer = ObservabilityManager(output_dir=str(tmp_path / "run"), verbosity=0)
    observer.log_config({"evaluation_settings": reconstruction_settings(
        dataset, [task], task_llm, {"name": predictor_name})})
    saved_path = observer.save_prompt(prompt, step=0)
    ident = read_saved_prompt(Path(observer.output_dir) / saved_path)["prompt_id"]
    return observer.output_dir, ident


def test_decision_model_evaluation_uses_decision_predictor(tmp_path):
    pool = DecisionPool(choice="yes")
    run_dir, ident = _saved_run(tmp_path, task_llm=pool, predictor_name="decision")
    result = SingleRunContext(run_dir=run_dir).evaluate_prompt(ident, task_llm=pool, verbosity=0)
    assert len(pool.inputs) == 2
    assert pool.questions[0][0]["name"] == "rating"
    assert pool.questions[0][0]["type"] == "choice"
    assert result["metrics"]["rating"]["accuracy"]["value"] == 1
    assert result["predictions"]["pred_rating"].tolist() == [1, 1]


def test_saved_predictor_contradicting_model_raises(tmp_path):
    pool = DecisionPool()
    run_dir, ident = _saved_run(tmp_path, task_llm=pool, predictor_name="standard")
    with pytest.raises(ValueError, match="standard.*decision"):
        SingleRunContext(run_dir=run_dir).evaluate_prompt(ident, task_llm=pool, verbosity=0)
    assert pool.inputs == []


def test_model_sanitization():
    saved = safe_model_config({"name": "fake", "api_key_name": "SAFE_KEY", "api_key": "secret", "token": "secret"})
    assert "secret" not in json.dumps(saved)
    with pytest.raises(ValueError):
        safe_model_config({"name": "fake", "api_base": "https://user:secret@example.com"})


def test_gepa_training_uses_training_selection_batch(tmp_path, monkeypatch):
    import numpy as np
    from prompt_moose.algorithm.gepa import GEPA, GEPAMutator, GEPAParetoFrontier, GEPASearchTree
    from prompt_moose.metrics import Accuracy
    dataset, task, prompt = fixture_data(tmp_path)
    def forbidden(*args, **kwargs):
        raise AssertionError("test split used for GEPA selection")
    monkeypatch.setattr(type(dataset), "test", forbidden)
    seen = []
    def evaluate(self, prompt, eval_batch):
        seen.extend(s.inputs["text"] for s in eval_batch.samples)
        return np.array([[1] for s in eval_batch.samples], dtype=float)
    monkeypatch.setattr(GEPA, "evaluate_fn", evaluate)
    # Isolate the existing GEPANode private-attribute constructor incompatibility;
    # this regression checks split access and train persistence, not tree internals.
    monkeypatch.setattr(GEPASearchTree, "add_root", lambda self, **kwargs: None)
    monkeypatch.setattr(GEPA, "step", lambda self, **kwargs: None)
    def mutate(self, *, parent_prompt, train_batch, task_output_specs):
        return parent_prompt.with_instructions({"rating": "Mutated"}), {}
    monkeypatch.setattr(GEPAMutator, "mutate", mutate)
    mutator = GEPAMutator(task_llm=None, optimizer_llm=None, tasks=[task],
                          loss_computer={"name": "unused"}, gradient_computer={"name": "unused"},
                          prompt_optimizer={"name": "unused"})
    algo = GEPA(tree=GEPASearchTree(metric_classes=[Accuracy]), frontier=GEPAParetoFrontier(correct_fn=lambda pred, gt: np.all(pred == gt, axis=1)),
                mutator=mutator, max_budget=1, task_llm=None, optimizer_llm=None,
                tasks=[task], name="gepa", verbosity=0,
                loss_computer={"name": "unused"}, gradient_computer={"name": "unused"},
                prompt_optimizer={"name": "unused"})
    result = algo.train(dataset, prompt, str(tmp_path / "gepa"))
    assert seen and set(seen) <= {"training", "training2", "validation"}
    assert result["final_prompt_artifact"]
    assert not list((tmp_path / "gepa").glob("eval*"))
    assert len(list((tmp_path / "gepa" / "prompts").glob("*.yaml"))) == 1


def test_all_train_overrides_have_no_heldout_calls():
    root = Path(__file__).parents[1] / "src" / "prompt_moose"
    for path in [root / "prompt_algorithm.py", * (root / "algorithm").glob("*.py")]:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "train":
                names = [n.func.attr if isinstance(n.func, ast.Attribute) else n.func.id if isinstance(n.func, ast.Name) else ""
                         for n in ast.walk(node) if isinstance(n, ast.Call)]
                assert not {"test", "evaluate", "_evaluate_pareto_front", "should_evaluate_at_step"} & set(names), path
                assert "_evaluation_settings" in names, path
    gepa = (root / "algorithm" / "gepa.py").read_text(encoding="utf-8")
    assert "data=dataset.train(), dataset=dataset, step=0, full=True" in gepa


def test_model_config_override_builds_it_and_derives_predictor(tmp_path, monkeypatch):
    from prompt_moose.runtime_config import LLMConfig
    standard = Pool()
    standard._moose_model_config = {"name": "fake", "api_key_name": "SAVED_KEY"}
    run_dir, ident = _saved_run(tmp_path, task_llm=standard, predictor_name="standard")
    decision = DecisionPool()
    built = []
    def build(self):
        built.append(self.name)
        return decision
    monkeypatch.setattr(LLMConfig, "build", build)
    result = SingleRunContext(run_dir=run_dir).evaluate_prompt(
        ident, model_config={"name": "typesafe/jev-latest", "api_key_name": "JEV_KEY"}, verbosity=0)
    assert built == ["typesafe/jev-latest"]
    assert decision.inputs and decision.stopped
    assert result["metrics"]["rating"]["accuracy"]["value"] == 1
