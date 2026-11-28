"""Identity and strict resolution of content-addressed run prompt artifacts."""
import json
import re
from pathlib import Path


_ID = re.compile(r"[0-9a-f]{6}")
_FILENAME = re.compile(r"prompt_\d{14}_id_([0-9a-f]{6})\.json")


def validate_prompt_id(value: str) -> str:
    if not isinstance(value, str) or _ID.fullmatch(value) is None:
        raise ValueError("Prompt IDs must be six-character lowercase hexadecimal strings; legacy integer IDs are unsupported")
    return value


def canonical_prompt_content(prompt) -> str:
    """Complete portable content, without run identity or lifecycle metadata."""
    return json.dumps(prompt.artifact(), sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False)


def list_prompt_ids(run_dir) -> list[str]:
    """Every saved prompt ID in the run, in artifact (timestamp) order."""
    directory = Path(run_dir) / "prompts"
    if any(directory.glob("prompt_id_*.json")):
        raise ValueError("Legacy integer-ID prompt files are unsupported; create a new run")
    ids = []
    for path in sorted(directory.glob("prompt_*_id_*.json")):
        match = _FILENAME.fullmatch(path.name)
        if match is not None:
            ids.append(match.group(1))
    ids = list(dict.fromkeys(ids))
    for ident in ids:
        prompt_artifact_path(run_dir, ident)
    return ids


def prompt_artifact_path(run_dir, prompt_id: str) -> Path:
    """Resolve a unique saved ID and verify its persisted identity."""
    validate_prompt_id(prompt_id)
    directory = Path(run_dir) / "prompts"
    if any(directory.glob("prompt_id_*.json")):
        raise ValueError("Legacy integer-ID prompt files are unsupported; create a new run")
    matches = [p for p in directory.glob(f"prompt_*_id_{prompt_id}.json")
               if _FILENAME.fullmatch(p.name)]
    if len(matches) != 1:
        raise ValueError(f"Saved prompt ID {prompt_id} is missing or ambiguous")
    with matches[0].open(encoding="utf-8") as stream:
        saved = json.load(stream)
    if saved.get("prompt_id") != prompt_id:
        raise ValueError(f"Saved prompt ID {prompt_id} does not match its artifact")
    return matches[0]
