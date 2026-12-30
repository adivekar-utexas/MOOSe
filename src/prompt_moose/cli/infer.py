"""Independent saved-prompt prediction without ground truths or metrics."""
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Union

import pandas as pd
from morphic import Typed, validate
from pydantic import Field, create_model, field_validator, model_validator
from pydantic_settings import CliPositionalArg, CliUnknownArgs, SettingsConfigDict
from slowburn import SlowBurnLLM

from prompt_moose.context_manager import SingleRunContext
from prompt_moose.data_structures import Batch, DatasetSample, PredictionResult
from prompt_moose.prompt_artifacts import prompt_artifact_path, validate_prompt_id
from prompt_moose.prompt_template import PromptTemplate
from prompt_moose.runtime_config import (
    DatasetConfig,
    InferenceArgs,
    LLMConfig,
    output_spec_from_config,
)
from prompt_moose.task_output_spec import TaskOutputSpec
from prompt_moose.task_predictor import TaskPredictor, resolve_task_predictor_name

from ._command import CommandArgs, run_command
from .common import (
    RunArgs,
    cli_aliases,
    force_task_decisions,
    resolve_llm_flags,
    split_force_decisions_flag,
    yaml_schema,
)


class InferCommandArgs(CommandArgs):
    command = "infer"
    config_path: CliPositionalArg[str] = Field(
        description="Main experiment YAML containing train.task_llm and run.output_dir.",
    )
    id: str = Field(description="Saved six-character prompt ID.")
    data: Optional[str] = Field(None, description="Input CSV/parquet; overrides dataset infer/test paths.")
    infer: InferenceArgs = Field(default_factory=InferenceArgs)

    @field_validator("id")
    @classmethod
    def check_id(cls, value: str) -> str:
        return validate_prompt_id(value)


class _InferenceTrain(Typed):
    model_config = SettingsConfigDict(extra="ignore")
    task_llm: LLMConfig


class _InferenceConfig(Typed):
    model_config = SettingsConfigDict(extra="ignore")
    train: _InferenceTrain
    dataset: str
    run: RunArgs
    infer: InferenceArgs = Field(default_factory=InferenceArgs)

    @model_validator(mode="before")
    @classmethod
    def inherit_model(cls, values: Dict[str, object]) -> Dict[str, object]:
        raw_inference: object = values.get("infer")
        if raw_inference is not None and not isinstance(raw_inference, dict):
            raise ValueError(f"infer must be a mapping, received {raw_inference!r}")
        inference: Dict[str, object] = dict(raw_inference) if raw_inference is not None else {}
        overrides: object = inference.get("task_llm")
        if overrides is not None and not isinstance(overrides, dict):
            raise ValueError(f"infer.task_llm must be a mapping or null, received {overrides!r}")
        training: object = values["train"]
        if not isinstance(training, dict):
            raise ValueError(f"train must be a mapping, received {training!r}")
        training_model: object = training["task_llm"]
        if not isinstance(training_model, dict):
            raise ValueError(f"train.task_llm must be a mapping, received {training_model!r}")
        inference["task_llm"] = {**training_model, **(overrides if overrides is not None else {})}
        return {**values, "infer": inference}


class _InferenceDataset(Typed):
    model_config = SettingsConfigDict(extra="ignore")
    dataset: DatasetConfig


def _input_path(*, explicit: Optional[str], dataset: DatasetConfig, root: Path) -> Path:
    if explicit is not None:
        return Path(explicit).resolve()
    configured: Optional[str] = dataset.path.get("infer")
    if configured is None:
        configured = dataset.path.get("test")
    if configured is None:
        raise ValueError("Inference requires --data or dataset.setup.path.infer/test")
    return (root / configured).resolve()


def _sample_data(data: pd.DataFrame, settings: InferenceArgs) -> pd.DataFrame:
    if len(data) == 0:
        raise ValueError("Inference input contains no rows")
    if settings.infer_size is None:
        return data.reset_index(drop=True)
    count: int = (max(1, int(len(data) * settings.infer_size))
                  if settings.infer_size <= 1 else int(settings.infer_size))
    if count > len(data):
        raise ValueError(f"infer_size requests {count} rows but input contains {len(data)}")
    return data.sample(n=count, random_state=settings.seed).reset_index(drop=True)


@validate
def infer(args: InferCommandArgs, overrides: Optional[List[str]] = None, force_decisions: bool = False) -> str:
    """Predict using one saved prompt and persist lossless rows and safe metadata.

    Args:
        args: Validated command arguments.
        overrides: Native dotted inference overrides from the command line.
        force_decisions: Route the inference task model through the decision predictor.

    Returns:
        Path of the written parquet file.

    Raises:
        ValueError: Input, prompt, prediction or output contracts are invalid.
    """
    config_path: Path = Path(args.config_path).resolve()
    config: _InferenceConfig = cli_aliases(yaml_schema(_InferenceConfig, config_path)).parse_cli_args(
        resolve_llm_flags(overrides or [], root=config_path.parent))
    settings: InferenceArgs = config.infer
    dataset_path: Path = (config_path.parent / config.dataset).resolve()
    dataset: DatasetConfig = yaml_schema(_InferenceDataset, dataset_path).parse_cli_args([]).dataset
    source: Path = _input_path(explicit=args.data, dataset=dataset, root=dataset_path.parent)
    if source.suffix.lower() == ".csv":
        data: pd.DataFrame = pd.read_csv(source)
    elif source.suffix.lower() == ".parquet":
        data = pd.read_parquet(source)
    else:
        raise ValueError(f"Inference input must be CSV or parquet, received {source}")
    data = _sample_data(data, settings)
    artifact: Path = prompt_artifact_path(config.run.output_dir, args.id)
    prompt: PromptTemplate = PromptTemplate.load_artifact(str(artifact))
    if set(prompt.input_col_labels) != set(dataset.input_cols):
        raise ValueError(f"Saved prompt inputs {list(prompt.input_col_labels)} differ from dataset inputs {dataset.input_cols}")
    expected_tasks: Set[str] = {entry["task_name"] for entry in dataset.task_entries()}
    if {task.task_name for task in prompt.tasks} != expected_tasks:
        raise ValueError(f"Saved prompt tasks differ from dataset tasks {sorted(expected_tasks)}")
    missing: Set[str] = set(dataset.input_cols) - set(data.columns)
    if len(missing) > 0 or data[dataset.input_cols].isna().any().any():
        raise ValueError(f"Inference input requires non-null columns {dataset.input_cols}; missing: {sorted(missing)}")
    output_columns: List[str] = [f"pred_{task.task_name}" for task in prompt.tasks] + [
        "llm prompt", "raw_response",
    ]
    collisions: Set[str] = set(output_columns) & set(data.columns)
    if len(collisions) > 0:
        raise ValueError(f"Inference output columns collide with original input columns: {sorted(collisions)}")
    if settings.task_llm is None:
        raise ValueError("Inference task_llm was not resolved from train.task_llm")
    if force_decisions:
        force_task_decisions(settings.task_llm)
    safe_model: Dict[str, object] = SingleRunContext.safe_model_config(settings.task_llm.model_dump(mode="json"))
    samples: List[DatasetSample] = [DatasetSample(
        sample_id=str(index), inputs={column: row[column] for column in dataset.input_cols}, ground_truths={}
    ) for index, row in data.iterrows()]
    task_output_specs: Dict[str, TaskOutputSpec] = {
        entry["task_name"]: output_spec_from_config(entry["output_spec"]) for entry in dataset.task_entries()
    }
    pool: SlowBurnLLM = settings.task_llm.build()
    try:
        predictions: List[PredictionResult] = TaskPredictor.of(resolve_task_predictor_name(task_llm=pool)).predict(
            batch=Batch(step=0, samples=samples), prompt_template=prompt,
            llm_pool=pool, verbosity=config.run.verbosity,
            task_output_specs=task_output_specs, input_col_labels=prompt.input_col_labels,
        )
    finally:
        pool.stop()
    by_id: Dict[str, PredictionResult] = {prediction.sample_id: prediction for prediction in predictions}
    if len(predictions) != len(samples) or set(by_id) != {sample.sample_id for sample in samples}:
        raise ValueError("Inference must return exactly one prediction per input row")
    for sample in samples:
        prediction: PredictionResult = by_id[sample.sample_id]
        missing_tasks: Set[str] = {task.task_name for task in prompt.tasks} - set(prediction.task_outputs)
        if prediction.parser_error is not None or len(missing_tasks) > 0:
            raise ValueError(f"Invalid prediction for sample {sample.sample_id}: {prediction.parser_error}; missing tasks {sorted(missing_tasks)}")
    for task in prompt.tasks:
        values: List[Union[int, str]] = [by_id[sample.sample_id].task_outputs[task.task_name] for sample in samples]
        mapping: Optional[Dict[str, int]] = prompt.task_output_mappings.get(task.task_name)
        if mapping is not None and len(mapping) > 0:
            labels_by_code: Dict[int, str] = {code: label for label, code in mapping.items()}
            if len(labels_by_code) != len(mapping):
                raise ValueError(f"Cannot export labels for task {task.task_name!r}: mapping codes must be unique; received {mapping}")
            unknown = set(values) - set(labels_by_code)
            if len(unknown) > 0:
                raise ValueError(f"Cannot export labels for task {task.task_name!r}: predictions {unknown} are not in mapping {mapping}")
            values = [labels_by_code[value] for value in values]
        data[f"pred_{task.task_name}"] = values
    data["llm prompt"] = [by_id[sample.sample_id].prompt for sample in samples]
    data["raw_response"] = [by_id[sample.sample_id].raw_response for sample in samples]
    stamp: str = datetime.now().strftime("%Y%m%d%H%M%S")
    destination: Path = Path(config.run.output_dir) / "infer" / f"infer-{args.id}__{stamp}.parquet"
    metadata_path: Path = destination.with_suffix(".json")
    if destination.exists() or metadata_path.exists():
        raise FileExistsError(f"Inference output already exists: {destination}")
    metadata: Dict[str, object] = {
        "prompt_id": args.id, "prompt_artifact": str(artifact.resolve()),
        "prompt_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        "input_path": str(source), "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "config_path": str(config_path), "dataset_path": str(dataset_path),
        "task_llm": safe_model, "infer_size": settings.infer_size, "seed": settings.seed,
        "row_count": len(data), "input_columns": dataset.input_cols,
        "output_columns": output_columns, "created_at": stamp,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(destination, engine="pyarrow", index=False)
    with metadata_path.open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, allow_nan=False)
    print(str(destination))
    return str(destination)


class _InferInvocation(CommandArgs):
    command = "infer"
    model_config = SettingsConfigDict(cli_ignore_unknown_args=True)
    config_path: CliPositionalArg[str]
    id: str
    data: Optional[str] = None
    overrides: CliUnknownArgs


def _run_inference(args: _InferInvocation, *, force_decisions: bool = False) -> None:
    infer(InferCommandArgs(config_path=args.config_path, id=args.id, data=args.data), args.overrides,
          force_decisions=force_decisions)


@validate
def main(argv: Optional[List[str]] = None) -> int:
    """Run the standalone inference command with native dotted overrides."""
    arguments, force_decisions = split_force_decisions_flag(list(sys.argv[1:] if argv is None else argv))
    return run_command(
        schema=_InferInvocation,
        handler=lambda args: _run_inference(args, force_decisions=force_decisions),
        argv=arguments,
        help_schema=cli_aliases(create_model("InferHelpArgs", __base__=InferCommandArgs)),
        usage="moose infer CONFIG [--id ID] [--FIELD VALUE ...]\n"
              "       moose infer CONFIG --help",
    )
