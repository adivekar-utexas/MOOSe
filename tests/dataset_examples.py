"""Explicit dataset metadata for tests, not a production dataset registry."""
from prompt_moose.runtime_config import DatasetConfig


def dataset_example(name="BRIGHTER", **overrides):
    wildguard = name == "WildGuard"
    names = (["prompt_harm_label", "response_harm_label", "response_refusal_label"] if wildguard
             else ["anger", "fear", "joy", "sadness", "surprise"])
    mappings = ({"prompt_harm_label": {"harmful": 0, "unharmful": 1},
                 "response_harm_label": {"harmful": 0, "unharmful": 1},
                 "response_refusal_label": {"compliance": 0, "refusal": 1}} if wildguard else {})
    params = {"name": name, "input_cols": ["prompt", "response"] if wildguard else ["text"],
              "tasks": {t: {"task_name": t, "task_description": f"Predict {t}", "gt_col": t,
                            "output_spec": {"type": "ordinal_int", "min_val": 0, "max_val": 1 if wildguard else 3},
                            "mappings": mappings.get(t, {}), "loss": "accuracy"} for t in names}}
    if wildguard:
        params["hf_split_configs"] = {"test": "wildguardtest"}
    params.update(overrides)
    return DatasetConfig(**params)


def runtime_example(generator, dataset_name="BRIGHTER", **kwargs):
    config = generator.runtime_config(dataset_name=dataset_name, **kwargs).model_dump()
    data = dataset_example(dataset_name).model_dump()
    config["dataset"].update(input_cols=data["input_cols"], tasks=data["tasks"])
    config["task_losses"] = {t: "accuracy" for t in data["tasks"]}
    config["algorithm"]["prompt"]["prefix"] = "Evaluate the following tasks."
    config["algorithm"]["prompt"]["input_col_labels"] = {c: c for c in data["input_cols"]}
    config["algorithm"]["prompt"]["initial_instructions"] = [
        {t: f"<Enter your instruction here for {t}>" for t in data["tasks"]}]
    return config
