r"""Run JEV inference on saved WildGuard prompt fa290e, without retraining.

From the repository root:
    .venv\Scripts\python.exe expt\decisions_poc.py

Uses infer.task_llm in configs/algo/opro_params.yaml. The TYPESAFE_API_KEY
environment variable must contain a key issued by TypeSafe. Additional
arguments are forwarded to the inference CLI, including --data,
--infer.infer-size and --help. Predictions and metadata are written under
outputs/opro/wildguard/infer; existing prompt artifacts are not modified.
"""
import sys
from pathlib import Path
from typing import List, Optional

from morphic import validate

from prompt_moose.cli.infer import main as infer_main


@validate
def main(argv: Optional[List[str]] = None) -> int:
    """Invoke the normal decision inference pipeline for the saved POC run."""
    root: Path = Path(__file__).resolve().parents[1]
    arguments: List[str] = list(sys.argv[1:] if argv is None else argv)
    return infer_main([
        "--path", str(root / "configs" / "algo" / "opro_params.yaml"),
        "--id", "fa290e",
        "--run.output-dir", str(root / "outputs" / "opro" / "wildguard"),
        *arguments,
    ])


if __name__ == "__main__":
    raise SystemExit(main())
