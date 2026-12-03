"""Shared saved-prompt selection for evaluation.

``best_macro`` expands the final selection of single-prompt algorithms
(``best_macro.yaml``); ``final_front`` expands EmoPrompt's final Pareto front
(``pareto-front.yaml``). Each selector is valid only for runs that saved its file.
"""
from pathlib import Path

from prompt_moose.prompt_artifacts import (BEST_MACRO, BEST_MACRO_FILE, FINAL_FRONT, PARETO_FRONT_FILE,
                                         load_yaml, prompt_artifact_path, validate_prompt_id)

SELECTORS = (BEST_MACRO, FINAL_FRONT)


def parse_prompt_ids(values) -> list[str]:
    return [value if value in SELECTORS else validate_prompt_id(value) for value in values]


def default_selection(run_dir) -> list[str]:
    """The run's own final selection: ``final_front`` for EmoPrompt runs, else ``best_macro``."""
    return [FINAL_FRONT] if (Path(run_dir) / PARETO_FRONT_FILE).is_file() else [BEST_MACRO]


def _final_front_ids(run_dir) -> list[str]:
    path = Path(run_dir) / PARETO_FRONT_FILE
    if not path.is_file():
        hint = (f" This run saved {BEST_MACRO_FILE}; use {BEST_MACRO}."
                if (Path(run_dir) / BEST_MACRO_FILE).is_file() else "")
        raise ValueError(f"Run has no {PARETO_FRONT_FILE}; {FINAL_FRONT} requires a completed EmoPrompt run.{hint}")
    document = load_yaml(path)
    members = document.get("members") if isinstance(document, dict) else None
    if not isinstance(members, list) or len(members) == 0:
        raise ValueError(f"{PARETO_FRONT_FILE} must contain a nonempty final front")
    return [validate_prompt_id(member["prompt_id"]) for member in members]


def _best_macro_ids(run_dir) -> list[str]:
    path = Path(run_dir) / BEST_MACRO_FILE
    if not path.is_file():
        hint = (f" This is an EmoPrompt run; use {FINAL_FRONT}."
                if (Path(run_dir) / PARETO_FRONT_FILE).is_file() else "")
        raise ValueError(f"Run has no {BEST_MACRO_FILE}; {BEST_MACRO} requires a completed single-prompt "
                         f"training run with a saved final selection.{hint}")
    document = load_yaml(path)
    library = document.get("prompt", {}).get("initial_instruction") if isinstance(document, dict) else None
    if not isinstance(library, dict) or not library:
        raise ValueError(f"{BEST_MACRO_FILE} must contain a nonempty prompt.initial_instruction mapping")
    return [validate_prompt_id(key) for key in library]


def resolve_prompt_ids(run_dir, selections) -> list[str]:
    ids = []
    for selected in parse_prompt_ids(selections):
        if selected == FINAL_FRONT:
            ids.extend(_final_front_ids(run_dir))
        elif selected == BEST_MACRO:
            ids.extend(_best_macro_ids(run_dir))
        else:
            ids.append(selected)
    ids = list(dict.fromkeys(ids))
    for ident in ids:
        prompt_artifact_path(run_dir, ident)
    return ids
