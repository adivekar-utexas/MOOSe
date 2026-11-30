"""Offline integration checks for the family runner's refusal retries."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import yaml


@pytest.fixture
def runner(tmp_path):
    bash = (
        r"C:\Program Files\Git\bin\bash.exe"
        if os.name == "nt"
        else shutil.which("bash")
    )
    if not bash or not Path(bash).is_file():
        pytest.skip("Bash is required for the family runner")
    script = tmp_path / "expt" / "run_openai_family.sh"
    script.parent.mkdir()
    source = Path(__file__).resolve().parents[1] / "expt" / script.name
    script.write_bytes(source.read_bytes().replace(b"\r\n", b"\n"))
    config_dir = tmp_path / "configs"
    (config_dir / "algo").mkdir(parents=True)
    (config_dir / "data").mkdir()
    (config_dir / "algo" / "opro_params_openai.yaml").write_text("name: opro\n")
    dataset = config_dir / "data" / "wildguard_dataset.yaml"
    dataset.write_text(
        "dataset:\n  setup:\n    seed: 42\n"
        "    path: {train: ../../expt/train.parquet, test: null}\n"
        "    data_dir: ../../expt\n"
    )
    for algorithm in ("opro", "gpo", "textgrad"):
        for name in ("brighter", "help2steer", "wildguard"):
            if (algorithm, name) == ("opro", "wildguard"):
                continue
            output = tmp_path / "outputs" / "gpt-decision-deepseek-optim" / algorithm / name
            output.mkdir(parents=True)
            (output / "run_summary.json").write_text('{"completed_at":"done"}')
    executable = tmp_path / "fake.sh"
    executable.write_text(
        '#!/usr/bin/env bash\n'
        'printf "%s\\n" "$*" >> calls\n'
        'case "$FAKE_MODE" in\n'
        'once) if [[ -f attempted ]]; then exit 0; fi; touch attempted ;;\n'
        'generic) echo "APIError: server error 502"; exit 1 ;;\n'
        'interrupt) echo "OpenAI refused to answer question"; exit 130 ;;\n'
        'success) exit 0 ;;\n'
        'esac\n'
        'echo \'APIError: OpenAI refused to answer question "response_refusal_label"\'\n'
        'exit 1\n'
    )
    executable.chmod(0o755)
    environment = {
        **os.environ,
        "PROMPTMOO_BIN": executable.as_posix(),
        "PROMPTMOO_PYTHON": Path(sys.executable).as_posix(),
        "OPENROUTER_API_KEY": "test",
        "AG0": "test",
    }

    def run(mode):
        return subprocess.run(
            [str(bash), script.as_posix()],
            cwd=tmp_path,
            env={**environment, "FAKE_MODE": mode},
            capture_output=True,
            text=True,
            timeout=30,
        )

    return tmp_path, dataset, run


@pytest.mark.parametrize(
    "mode,exit_code,attempts,seed",
    [("once", 0, 2, 43), ("always", 1, 4, 45), ("generic", 1, 1, None),
     ("interrupt", 130, 1, None)],
)
def test_refusal_retries_are_specific_and_bounded(runner, mode, exit_code, attempts, seed):
    root, source, run = runner
    original = source.read_bytes()
    result = run(mode)
    assert result.returncode == exit_code, result.stdout + result.stderr
    calls = (root / "calls").read_text().splitlines()
    assert len(calls) == attempts
    assert all("--resume" in call for call in calls)
    assert source.read_bytes() == original
    retry = root / "outputs" / "gpt-decision-deepseek-optim" / "opro" / "wildguard" / "resume_dataset.yaml"
    if seed is None:
        assert not retry.exists()
    else:
        setup = yaml.safe_load(retry.read_text())["dataset"]["setup"]
        assert setup["seed"] == seed
        assert Path(setup["path"]["train"]) == root / "expt" / "train.parquet"
        assert setup["path"]["test"] is None
        assert Path(setup["data_dir"]) == root / "expt"


def test_retry_dataset_is_reused_across_invocations(runner):
    root, _, run = runner
    first = run("once")
    assert first.returncode == 0, first.stdout + first.stderr
    second = run("success")
    assert second.returncode == 0, second.stdout + second.stderr
    last_call = (root / "calls").read_text().splitlines()[-1]
    assert "resume_dataset.yaml" in last_call
    retry = root / "outputs" / "gpt-decision-deepseek-optim" / "opro" / "wildguard" / "resume_dataset.yaml"
    assert yaml.safe_load(retry.read_text())["dataset"]["setup"]["seed"] == 43
