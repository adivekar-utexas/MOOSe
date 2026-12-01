"""Shared saved-prompt selection for evaluation."""
import json
from pathlib import Path


def parse_prompt_ids(values) -> list[str]:
    from prompt_moo.prompt_artifacts import validate_prompt_id

    return [value if value == "best" else validate_prompt_id(value) for value in values]


def resolve_prompt_ids(run_dir, selections) -> list[str]:
    from prompt_moo.prompt_artifacts import load_yaml, prompt_artifact_path, validate_prompt_id
    selections = parse_prompt_ids(selections)
    ids = []
    for selected in selections:
        if selected == "best":
            front_path = Path(run_dir) / "Pareto-Front.json"
            if front_path.is_file():
                with front_path.open(encoding="utf-8") as stream:
                    members = json.load(stream)["members"]
                if len(members) == 0:
                    raise ValueError("Pareto-Front.json must contain a nonempty final front")
                ids.extend(validate_prompt_id(member["prompt_id"]) for member in members)
                continue
            path = Path(run_dir) / "best_prompt.yaml"
            if not path.is_file():
                raise ValueError("Run has no best_prompt.yaml; best requires a completed training run with a saved final selection")
            document = load_yaml(path)
            library = document.get("prompt", {}).get("initial_instruction") if isinstance(document, dict) else None
            if not isinstance(library, dict) or not library:
                raise ValueError("best_prompt.yaml must contain a nonempty prompt.initial_instruction mapping")
            for key in library:
                ids.append(validate_prompt_id(key))
        else:
            ids.append(selected)
    ids = list(dict.fromkeys(ids))
    for ident in ids:
        prompt_artifact_path(run_dir, ident)
    return ids
