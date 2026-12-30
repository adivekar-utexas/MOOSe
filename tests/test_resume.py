"""Resume interrupted runs (OPRO, GPO, TextGrad, EmoPrompt) and the previous-result guard.

All model calls are offline mocks. Each scenario fails mid-run, then resumes
and checks the restart step, restored prompt and restored algorithm state.
"""
import json
import os
import random
from typing import Any, ClassVar, Dict, List

import pandas as pd
import pytest

from prompt_moose.algorithm import GPO, OPRO, TextGrad
from prompt_moose.algorithm.emoprompt import EmoPrompt
from prompt_moose.config import temp_config
from prompt_moose.data_input import Dataset
from prompt_moose.data_structures import Task
from prompt_moose.exceptions import DirectoryContainsPreviousResultException
from prompt_moose.prompt_template import PromptTemplate
from prompt_moose.resume import check_output_dir, find_resume_point

TASKS = [
    Task(task_name="fluency", task_description="Evaluate fluency",
         task_instruction="Rate fluency.", gt_col="fluency"),
    Task(task_name="consistency", task_description="Evaluate consistency",
         task_instruction="Rate consistency.", gt_col="consistency"),
]
TASK_LOSSES = {"fluency": "accuracy", "consistency": "accuracy"}


class _Future:
    def __init__(self, value):
        self._value = value

    def result(self, timeout=None):
        return self._value


class _TaskLLM:
    _prompt_suffix = ""

    def call_llm_batch(self, *, prompts, verbosity=0, validator=None, **kwargs):
        results = ['{"fluency": 3, "consistency": 4}'] * len(prompts)
        if validator is not None:
            results = [validator(r) for r in results]
        return _Future(results)


class _OptimizerLLM:
    """Returns ``instr <n>`` instructions for call n; raises once on ``fail_on_call``."""

    _prompt_suffix = ""

    def __init__(self, *, fail_on_call=None):
        self.calls = 0
        self.prompts: List[str] = []
        self.fail_on_call = fail_on_call

    def call_llm_batch(self, *, prompts, verbosity=0, validator=None, **kwargs):
        self.calls += 1
        self.prompts.extend(prompts)
        if self.calls == self.fail_on_call:
            # Not a per-candidate ValueError/RuntimeError, which algorithms skip.
            raise TimeoutError("simulated optimizer outage")
        if validator is None:
            return _Future(["Textual feedback: be more specific."] * len(prompts))
        response = json.dumps({"instructions": {
            "fluency": {"instructions": f"fluency instr {self.calls}", "criteria": {}},
            "consistency": {"instructions": f"consistency instr {self.calls}", "criteria": {}},
        }})
        return _Future([validator(response) for _ in prompts])


class _DS(Dataset):
    _allow_subclass_override = True
    dataset_name = "ResumeDS"
    train_size = 12
    test_size = 2
    input_cols = ["text"]
    gt_cols = ["fluency", "consistency"]
    task_losses = TASK_LOSSES
    tasks: ClassVar[List[Task]] = TASKS

    @classmethod
    def setup(cls, base_dir=None, force_download=False):
        pass

    def _train_rows(self) -> pd.DataFrame:
        return pd.DataFrame({"text": [f"text {i}" for i in range(12)],
                             "fluency": [i % 5 + 1 for i in range(12)],
                             "consistency": [(i + 2) % 5 + 1 for i in range(12)]})

    def test(self) -> pd.DataFrame:
        return self.train().head(2)


def _prompt() -> PromptTemplate:
    return PromptTemplate(skeleton="Rate the text.", tasks=TASKS,
                          instruction={t.task_name: t.task_instruction for t in TASKS},
                          input_col_labels={"text": "Text"})


def _build(name: str, optimizer_llm: _OptimizerLLM, steps: int = 4):
    common: Dict[str, Any] = dict(task_llm=_TaskLLM(), optimizer_llm=optimizer_llm, tasks=TASKS,
                                  steps=steps, batch_size=4, name="resume", verbosity=0)
    if name == "opro":
        return OPRO(**common, task_losses=TASK_LOSSES, k=10, num_candidates=1, num_task_demonstrations=0)
    if name == "gpo":
        return GPO(**common, task_losses=TASK_LOSSES, num_candidates=1, num_task_demonstrations=0,
                   trajectory_strategy="importance")
    if name == "textgrad":
        return TextGrad(**common, gradient_llm=optimizer_llm, loss_llm=optimizer_llm,
                        task_losses=TASK_LOSSES, validation_metric="accuracy", val_size=4)
    return EmoPrompt(**common, task_losses=TASK_LOSSES, num_candidates=2, population_size=3,
                     initial_prompts=[_prompt().with_instructions({"fluency": f"seed {i}", "consistency": f"seed {i}"})
                                      for i in range(3)])


def _train(algo, out, **kwargs):
    # EmoPrompt's mutate (1 optimizer call) vs combine (2 calls) coin flips must match
    # between a probe run and the run whose optimizer call is made to fail.
    random.seed(0)
    with temp_config(substep_delay=0.0, batch_invocation_timeout=10.0):
        return algo.train(dataset=_DS(data_dir="."), initial_prompt=_prompt(), output_dir=str(out), **kwargs)


def _summary(out) -> Dict[str, Any]:
    return json.loads((out / "run_summary.json").read_text(encoding="utf-8"))


def _steps(out) -> List[int]:
    lines = (out / "steps_summary.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["step"] for line in lines if json.loads(line).get("type") != "error"]


@pytest.mark.parametrize("name", ["opro", "gpo", "textgrad", "emoprompt"])
def test_resume_restarts_at_error_step_with_logged_state(tmp_path, name):
    # Count the optimizer calls of steps 1-2, then fail the first call of step 3.
    probe = _OptimizerLLM()
    _train(_build(name, probe, steps=2), tmp_path / "probe")
    out = tmp_path / name
    # TextGrad wraps the outage in RuntimeError; the message is preserved.
    with pytest.raises((TimeoutError, RuntimeError), match="simulated optimizer outage"):
        _train(_build(name, _OptimizerLLM(fail_on_call=probe.calls + 1)), out)
    summary = _summary(out)
    assert summary["error_step"] == 3
    assert _steps(out) == [1, 2]

    point = find_resume_point(str(out), algo_name=summary["config"]["algo_name"])
    assert (point.start_step, point.error_step) == (3, 3)

    with pytest.raises(DirectoryContainsPreviousResultException):
        _train(_build(name, _OptimizerLLM()), out)

    resumed_llm = _OptimizerLLM()
    algo = _build(name, resumed_llm)
    if name == "emoprompt":
        expected = {m.member_id for m in pd.read_parquet(out / "pareto_fronts" / "pareto_front_2.parquet")
                    .query("survived").itertuples()}
    else:
        record = pd.read_parquet(out / "run_logs" / "step_0002.parquet").iloc[0]
        expected_prompt = point.prompt_after(2)
        if name in ("opro", "gpo"):
            expected_trajectory = json.loads(record["algorithm_state"])["trajectory"]
    result = _train(algo, out, resume=True)

    summary = _summary(out)
    assert _steps(out) == [1, 2, 3, 4]
    assert summary["completed_at"] is not None and "error" not in summary
    assert summary["resumes"][0]["start_step"] == 3 and summary["resumes"][0]["error_step"] == 3
    assert summary["total_steps"] == 4
    if name == "emoprompt":
        restored = pd.read_parquet(out / "run_logs" / "step_0003.parquet").iloc[0]
        parent_ids = {pid for ids in pd.read_parquet(out / "run_logs" / "step_0003.parquet")["parent_ids"]
                      for pid in json.loads(ids)}
        assert parent_ids <= expected
        assert json.loads(restored["algorithm_context"])["population_size"] == len(expected)
        assert result["pareto_front"]
        return
    first = pd.read_parquet(out / "run_logs" / "step_0003.parquet").iloc[0]
    assert point.load_prompt(first["old_prompt_artifact"]) == expected_prompt
    if name in ("opro", "gpo"):
        # algorithm_context is logged after step 3 pushes its current prompt onto the restored trajectory.
        restored = json.loads(first["algorithm_context"])["trajectory"]
        restored_before_push = [e for e in restored if e["push_order"] <= max(x["push_order"] for x in expected_trajectory)]
        assert sorted(e["push_order"] for e in restored_before_push) == sorted(e["push_order"] for e in expected_trajectory)
        assert ({json.dumps(e["instructions"], sort_keys=True) for e in restored_before_push}
                == {json.dumps(e["instructions"], sort_keys=True) for e in expected_trajectory})
        assert len(restored) == len(expected_trajectory) + 1
        assert "fluency instr 2" in resumed_llm.prompts[0]
    else:
        gate = json.loads(record["algorithm_state"])["validation_gate"]["current_validation_score"]
        assert json.loads(first["validation_gate"])["current_score"] == gate


@pytest.mark.parametrize("name", ["opro", "gpo", "textgrad", "emoprompt"])
@pytest.mark.parametrize("interrupt_step", [1, 3])
def test_resume_keyboard_interrupt_without_error_metadata(tmp_path, monkeypatch, name, interrupt_step):
    probe = _OptimizerLLM()
    if interrupt_step > 1:
        _train(_build(name, probe, steps=interrupt_step - 1), tmp_path / "probe")
    fail_on_call = probe.calls + 1
    original = _OptimizerLLM.call_llm_batch

    def interrupted_call(self, **kwargs):
        if self.calls + 1 == fail_on_call:
            raise KeyboardInterrupt()
        return original(self, **kwargs)

    out = tmp_path / name
    with monkeypatch.context() as patch:
        patch.setattr(_OptimizerLLM, "call_llm_batch", interrupted_call)
        with pytest.raises(KeyboardInterrupt):
            _train(_build(name, _OptimizerLLM()), out)

    summary = _summary(out)
    assert "error_step" not in summary and "error" not in summary
    assert "completed_at" not in summary
    previous_steps = list(range(1, interrupt_step))
    if previous_steps:
        assert _steps(out) == previous_steps
    else:
        assert not (out / "steps_summary.jsonl").exists()
    point = find_resume_point(str(out), algo_name=summary["config"]["algo_name"])
    assert point.start_step == interrupt_step
    assert point.error_step is None
    previous_logs = {
        step: (out / "run_logs" / f"step_{step:04d}.parquet").read_bytes()
        for step in previous_steps
    }

    _train(_build(name, _OptimizerLLM()), out, resume=True)

    assert _steps(out) == [1, 2, 3, 4]
    assert _summary(out)["completed_at"]
    assert _summary(out)["resumes"][0]["start_step"] == interrupt_step
    for step, content in previous_logs.items():
        assert (out / "run_logs" / f"step_{step:04d}.parquet").read_bytes() == content


def test_resume_failure_in_first_step_restarts_from_initial_prompt(tmp_path):
    out = tmp_path / "opro"
    with pytest.raises(TimeoutError):
        _train(_build("opro", _OptimizerLLM(fail_on_call=1)), out)
    point = find_resume_point(str(out), algo_name="OPRO")
    assert (point.start_step, point.error_step) == (1, 1)
    _train(_build("opro", _OptimizerLLM()), out, resume=True)
    first = pd.read_parquet(out / "run_logs" / "step_0001.parquet").iloc[0]
    assert point.load_prompt(first["old_prompt_artifact"]) == point.load_prompt(
        _summary(out)["config"]["initial_prompt_artifact"])
    assert _steps(out) == [1, 2, 3, 4]


def test_check_output_dir_classifies_runs(tmp_path):
    assert check_output_dir(str(tmp_path / "missing"), resume=False) == "fresh"
    out = tmp_path / "done"
    _train(_build("opro", _OptimizerLLM(), steps=1), out)
    with pytest.raises(DirectoryContainsPreviousResultException):
        check_output_dir(str(out), resume=False)
    assert check_output_dir(str(out), resume=True) == "complete"
    with pytest.raises(ValueError, match="completed run"):
        find_resume_point(str(out), algo_name="OPRO")
    with pytest.raises(ValueError, match="produced by OPRO"):
        (out / "run_summary.json").write_text(json.dumps({**_summary(out), "completed_at": None}))
        find_resume_point(str(out), algo_name="GPO")


def test_resume_without_previous_run_starts_fresh(tmp_path):
    out = tmp_path / "fresh"
    _train(_build("opro", _OptimizerLLM(), steps=2), out, resume=True)
    assert _steps(out) == [1, 2]
    assert "resumes" not in _summary(out)


@pytest.mark.parametrize("name", ["opro", "gpo", "textgrad", "emoprompt"])
def test_train_val_predictions_are_logged_per_saved_prompt(tmp_path, name):
    from prompt_moose.prompt_artifacts import list_prompt_ids

    algo = _build(name, _OptimizerLLM(), steps=2)
    _train(algo, tmp_path)
    directory = tmp_path / "evals" / "val" / "train"
    files = sorted(directory.glob("train_val_prompt_*.parquet"))
    assert len(files) > 0
    saved = set(list_prompt_ids(str(tmp_path)))
    val_ids = [s.sample_id for s in algo._validation_batch.samples]
    for path in files:
        prompt_id = path.stem.removeprefix("train_val_prompt_")
        assert prompt_id in saved
        frame = pd.read_parquet(path)
        assert frame["sample_id"].tolist() == val_ids
        assert set(frame["prompt_id"]) == {prompt_id}
        assert {"inputs", "prompt", "raw_response", "gt_fluency", "pred_fluency", "pred_consistency"} <= set(frame)
        assert not any(column.endswith(("_accuracy", "_mae")) for column in frame)
