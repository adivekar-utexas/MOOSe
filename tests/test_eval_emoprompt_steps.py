"""Offline regression coverage for historical-front CLI evaluation."""
import json
from pathlib import Path

from expt import eval_emoprompt_steps
from prompt_moo.cli.common import load_config_args


def test_multiple_front_ids_are_one_cli_list_argument(tmp_path, monkeypatch):
    config = Path(__file__).resolve().parents[1] / "configs" / "algo" / "emoprompt_params.yaml"
    monkeypatch.setattr(eval_emoprompt_steps, "step_prompt_ids", lambda *_: {
        "0": ["abcdef", "aa1df1"], "1": ["aa1df1"]})
    monkeypatch.setattr(eval_emoprompt_steps, "_write_summary", lambda *_: None)
    calls = []

    def evaluate(argv):
        assert argv[0] == "eval"
        _, runtime, _ = load_config_args(argv[1], argv[2:])
        calls.append(runtime.config.eval.prompts_to_eval)
        assert runtime.config.eval.eval_size == 250
        assert runtime.config.eval.seed == 42
        return 0

    monkeypatch.setattr(eval_emoprompt_steps, "promptmoo_main", evaluate)
    assert eval_emoprompt_steps.main([
        str(tmp_path), "--config", str(config), "--steps", "1", "--eval-size", "250"]) == 0
    assert calls == [["abcdef", "aa1df1"], ["final_front"]]
    report = json.loads((tmp_path / "step_prompt_ids.json").read_text())
    assert report["step_prompt_ids"]["1"] == ["aa1df1"]
