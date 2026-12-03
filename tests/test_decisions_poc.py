"""Offline contracts for the saved-prompt JEV demonstration."""
import runpy
import sys
from pathlib import Path

import prompt_moose.cli.infer as infer_cli


POC = Path(__file__).resolve().parents[1] / "expt" / "decisions_poc.py"


def test_poc_uses_saved_wildguard_prompt_and_forwards_overrides(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(infer_cli, "main", lambda argv: calls.append(argv) or 0)
    monkeypatch.setattr(sys, "argv", [str(POC), "--infer.infer-size", "3"])
    monkeypatch.chdir(tmp_path)
    namespace = runpy.run_path(str(POC))
    assert namespace["main"]() == 0
    root = POC.parents[1]
    assert calls == [[
        "--path", str(root / "configs" / "algo" / "opro_params.yaml"),
        "--id", "fa290e", "--run.output-dir", str(root / "outputs" / "opro" / "wildguard"),
        "--infer.infer-size", "3",
    ]]
