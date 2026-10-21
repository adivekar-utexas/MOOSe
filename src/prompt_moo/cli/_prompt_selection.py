"""Shared saved-prompt selection for evaluation and export."""
import json
from pathlib import Path


def parse_prompt_ids(values):
    result = []
    for value in values:
        if value == "best":
            result.append(value)
        else:
            if isinstance(value, bool) or not isinstance(value, (str, int)):
                raise ValueError("prompt IDs must be nonnegative integers or best")
            ident = int(value)
            if ident < 0:
                raise ValueError("prompt IDs must be nonnegative")
            result.append(ident)
    return result


def resolve_prompt_ids(run_dir, selections):
    ids = []
    for selected in selections:
        if selected == "best":
            path = Path(run_dir) / "best_prompt.json"
            if not path.is_file():
                raise ValueError("Run has no best_prompt.json; best requires a completed training run with a saved final selection")
            with path.open(encoding="utf-8") as stream:
                library = json.load(stream).get("prompt", {}).get("initial_instruction")
            if not isinstance(library, dict) or not library:
                raise ValueError("best_prompt.json must contain a nonempty prompt.initial_instruction mapping")
            for key in library:
                if not isinstance(key, str) or not key.isdecimal():
                    raise ValueError("best_prompt.json instruction IDs must be nonnegative integers")
                ids.append(int(key))
        else:
            ids.append(selected)
    return list(dict.fromkeys(ids))
