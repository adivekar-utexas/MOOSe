"""Identity, strict resolution and YAML persistence of content-addressed run prompts.

A saved prompt file is a prompt configuration YAML: its ``prompt`` block holds the
rendering fields plus a one-entry ``initial_instruction`` library keyed by the
prompt ID, so it can be referenced directly as a main YAML ``prompt``. The
``artifact`` block holds identity and lifecycle metadata (ignored for training).
"""
import json
import re
from pathlib import Path

import yaml

#: Final selection of single-prompt algorithms: a prompt-config YAML keyed by final IDs.
BEST_MACRO_FILE = "best_macro.yaml"
#: EmoPrompt's ordered final rank-0 front manifest (members, metrics, aggregation policy).
PARETO_FRONT_FILE = "pareto-front.yaml"
#: Evaluation selectors expanding a run's final selection; each applies to one artifact.
BEST_MACRO = "best_macro"
FINAL_FRONT = "final_front"

_ID = re.compile(r"[0-9a-f]{6}")
_FILENAME = re.compile(r"prompt_\d{14}_id_([0-9a-f]{6})\.yaml")
RENDERING_FIELDS = ("prefix", "evaluation_directive", "skeleton", "input_col_labels",
                    "task_output_formats", "task_output_mappings")
_Loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


class _PromptDumper(getattr(yaml, "CSafeDumper", yaml.SafeDumper)):
    pass


def _represent_str(dumper, value: str):
    # Literal blocks keep multi-line prompt text readable; the emitter falls back
    # to quoting whenever a block scalar could not round-trip the value.
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style="|" if "\n" in value else None)


_PromptDumper.add_representer(str, _represent_str)


def validate_prompt_id(value: str) -> str:
    if not isinstance(value, str) or _ID.fullmatch(value) is None:
        raise ValueError("Prompt IDs must be six-character lowercase hexadecimal strings; legacy integer IDs are unsupported")
    return value


def canonical_prompt_content(prompt) -> str:
    """Complete portable content, without run identity or lifecycle metadata."""
    return json.dumps(prompt.artifact(), sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False)


def dump_yaml(document) -> str:
    """Readable UTF-8 YAML that is verified to load back unchanged."""
    text = yaml.dump(document, Dumper=_PromptDumper, sort_keys=False, allow_unicode=True, width=10**9)
    if yaml.load(text, Loader=_Loader) != document:
        raise ValueError("Prompt YAML does not round-trip its content")
    return text


def load_yaml(path):
    with open(path, encoding="utf-8") as stream:
        return yaml.load(stream, Loader=_Loader)


def to_prompt_document(saved: dict) -> dict:
    """Flat saved artifact (``PromptTemplate.artifact()`` + metadata) -> prompt-config YAML document."""
    artifact = dict(saved)
    prompt = {field: artifact.pop(field) for field in RENDERING_FIELDS if field in artifact}
    prompt["initial_instruction"] = {artifact.get("prompt_id", 0): artifact.pop("instruction")}
    return {"prompt": prompt, "artifact": artifact}


def from_prompt_document(document) -> dict:
    """Inverse of :func:`to_prompt_document`."""
    if not isinstance(document, dict) or set(document) != {"prompt", "artifact"}:
        raise ValueError("Saved prompt file must be a mapping with exactly the keys ['prompt', 'artifact']")
    prompt, artifact = document["prompt"], document["artifact"]
    if not isinstance(prompt, dict) or not isinstance(artifact, dict):
        raise ValueError("Saved prompt file 'prompt' and 'artifact' blocks must be mappings")
    prompt = dict(prompt)
    library = prompt.pop("initial_instruction", None)
    if not isinstance(library, dict) or len(library) != 1:
        raise ValueError("Saved prompt file must contain exactly one prompt.initial_instruction entry")
    (key, instruction), = library.items()
    if key != artifact.get("prompt_id", 0):
        raise ValueError(f"Saved prompt instruction key {key!r} does not match its artifact prompt_id")
    return {**artifact, **prompt, "instruction": instruction}


def read_saved_prompt(path) -> dict:
    """Load a saved prompt YAML as the flat artifact accepted by ``PromptTemplate.from_artifact``."""
    return from_prompt_document(load_yaml(path))


def write_saved_prompt(path, saved: dict) -> None:
    text = dump_yaml(to_prompt_document(saved))
    with open(path, "w", encoding="utf-8") as stream:
        stream.write(text)


def check_prompt_directory(directory) -> None:
    """Reject prompt directories written by older, unsupported layouts."""
    directory = Path(directory)
    if any(directory.glob("prompt_id_*.json")):
        raise ValueError("Legacy integer-ID prompt files are unsupported; create a new run")
    if any(directory.glob("prompt_*_id_*.json")):
        raise ValueError(f"{directory} holds JSON prompt files, which are unsupported; convert the run "
                         "with `python expt/migrate_prompts_to_yaml.py <run_dir>`")


def list_prompt_ids(run_dir) -> list[str]:
    """Every saved prompt ID in the run, in artifact (timestamp) order."""
    directory = Path(run_dir) / "prompts"
    check_prompt_directory(directory)
    ids = []
    for path in sorted(directory.glob("prompt_*_id_*.yaml")):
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
    check_prompt_directory(directory)
    matches = [p for p in directory.glob(f"prompt_*_id_{prompt_id}.yaml")
               if _FILENAME.fullmatch(p.name)]
    if len(matches) != 1:
        raise ValueError(f"Saved prompt ID {prompt_id} is missing or ambiguous")
    if read_saved_prompt(matches[0]).get("prompt_id") != prompt_id:
        raise ValueError(f"Saved prompt ID {prompt_id} does not match its artifact")
    return matches[0]
