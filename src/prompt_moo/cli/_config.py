from pathlib import Path
import yaml

def load_mapping(path):
    try:
        with Path(path).open(encoding="utf-8") as stream:
            value = yaml.safe_load(stream)
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: invalid YAML/JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path}: config root must be a mapping")
    return value



