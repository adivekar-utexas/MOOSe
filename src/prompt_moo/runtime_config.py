"""Typed, stateless configuration inputs; no CLI parsing or persistent registry."""
import copy
import os
from typing import Any, ClassVar, Dict, List, Optional

from morphic import Typed
from pydantic import Field, model_validator

from .data_input import Dataset
from .data_structures import Task
from .task_output_spec import TaskOutputSpec
from .types import _SerializedEnum


class ReasoningLevel(_SerializedEnum):
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"
    MAX = "max"


class LLMConfig(Typed):
    name: str
    api_key_name: str = "PROMPTMOO_API_KEY"
    api_base: Optional[str] = None
    reasoning: ReasoningLevel = ReasoningLevel.NONE
    temperature: Optional[float] = 0.7
    timeout: float = 300
    max_tokens: int = 16000
    max_concurrent: int = 10
    num_retries: int = 10
    max_calls_5h: Optional[int] = None
    max_calls_1w: Optional[int] = None
    budget_5h_usd: Optional[float] = None
    input_cost_per_token: Optional[float] = None
    output_cost_per_token: Optional[float] = None

    @model_validator(mode="after")
    def check_values(self):
        if not self.name.strip() or not self.api_key_name.isidentifier():
            raise ValueError("Model name and a single environment-variable name are required")
        if self.timeout <= 0 or self.max_tokens <= 0 or self.max_concurrent <= 0 or self.num_retries < 0:
            raise ValueError("Invalid LLM timeout, token, concurrency or retry limit")
        return self

    def build(self):
        from .algo_builder import _require_env, _register_model_cost
        from slowburn import create_llm, CostLimit
        from concurry import RateLimit, RateLimitAlgorithm
        key = _require_env(self.api_key_name)
        _register_model_cost({"task_model": self.model_dump()}, "task_model")
        limits = {"concurrency": self.max_concurrent}
        requests = [RateLimit(key="requests", capacity=value, window=window,
                              algorithm=RateLimitAlgorithm.GCRA)
                    for value, window in ((self.max_calls_5h, 18000), (self.max_calls_1w, 604800))
                    if value is not None]
        if requests:
            limits["requests"] = requests
        if self.budget_5h_usd is not None:
            limits["budget"] = [CostLimit(budget_usd=self.budget_5h_usd, window=18000,
                                          algorithm=RateLimitAlgorithm.GCRA)]
        return create_llm(model=self.name, api_key=key, api_base=self.api_base,
                          backend="Asyncio", limits=limits, temperature=self.temperature,
                          timeout=self.timeout, max_tokens=self.max_tokens,
                          num_retries=self.num_retries,
                          litellm_params={"reasoning_effort": self.reasoning.value},
                          on_pricing_unavailable="warn")


class DatasetConfig(Typed):
    mode: str = "file"
    name: str = "BRIGHTER"
    data_dir: str = "expt"
    path: Dict[str, str] = Field(default_factory=dict)
    format: str = "parquet"
    hf_id: Optional[str] = None
    hf_config: Optional[str] = None
    hf_token_env: Optional[str] = None
    split_map: Dict[str, str] = Field(default_factory=lambda: {"train": "train", "test": "test"})
    tasks: Any = Field(default_factory=list)
    train_size: Optional[int] = None
    test_size: Optional[int] = None
    val_size: Optional[int] = None
    val_fraction: float = 0.2
    seed: int = 42

    @model_validator(mode="after")
    def check_source(self):
        if self.mode not in ("file", "huggingface") or self.format not in ("csv", "parquet"):
            raise ValueError("Dataset mode must be file/huggingface and format csv/parquet")
        if self.mode == "huggingface" and not self.hf_id:
            raise ValueError("huggingface mode requires hf_id")
        if not 0 <= self.val_fraction < 1 or any(v is not None and v < 0 for v in (self.train_size, self.test_size, self.val_size)):
            raise ValueError("Invalid dataset split size/fraction")
        self.task_entries()
        return self

    def task_entries(self):
        """Normalized 1-to-1 task metadata: {task_name, task_description, gt_col}.

        ``dataset.tasks`` may be a nested mapping keyed by task name (the
        canonical form) or a legacy list of dicts/strings.  Each entry must
        carry ``task_name``, ``task_description`` and ``gt_col``; legacy
        plain-string entries are promoted using the preset description and a
        ``gt_col`` matching the task name.  An empty value selects every
        preset task.
        """
        preset = dataset_preset(self.name)
        raw = self.tasks
        if isinstance(raw, dict):
            raw = [(task_key, entry) for task_key, entry in raw.items()]
        entries = []
        for index, item in enumerate(raw or []):
            task_key = None
            if isinstance(item, tuple) and len(item) == 2:
                task_key, item = item
            where = f"dataset.tasks[{task_key}]" if task_key is not None else f"dataset.tasks[{index}]"
            if isinstance(item, str):
                item = {"task_name": item}
            if not isinstance(item, dict):
                raise ValueError(
                    f"{where} must be a mapping with task_name, "
                    f"task_description and gt_col; got {item!r}"
                )
            if task_key is not None and not item.get("task_name"):
                item = {**item, "task_name": task_key}
            missing = [f for f in ("task_name", "task_description", "gt_col") if not item.get(f)]
            if missing:
                raise ValueError(f"{where} is missing required field(s): {', '.join(missing)}")
            filled = {
                "task_description": preset["instructions"].get(item["task_name"], ""),
                "gt_col": item["task_name"],
            }
            entries.append({**filled, **item})
        if not entries:
            entries = [
                {"task_name": t, "task_description": preset["instructions"][t], "gt_col": t}
                for t in preset["instructions"]
            ]
        return entries

    def build(self):
        preset = dataset_preset(self.name)
        entries = self.task_entries()
        unknown = sorted({e["task_name"] for e in entries} - set(preset["instructions"]))
        if unknown:
            raise ValueError(f"Unknown dataset task(s): {', '.join(unknown)}")
        attrs = {"dataset_name": self.name, "input_cols": list(preset["input_cols"]),
                 "gt_cols": [e["gt_col"] for e in entries],
                 "tasks": [Task(task_name=e["task_name"], gt_col=e["gt_col"],
                     task_description=e["task_description"], task_instruction="") for e in entries],
                 "task_losses": {e["task_name"]: "accuracy" for e in entries},
                 "task_output_specs": {e["task_name"]: TaskOutputSpec.ordinal_int(min_val=0, max_val=preset["max"]) for e in entries},
                 "task_output_mappings": preset["mappings"]}
        # Runtime subclasses carry task metadata without importing experiment modules.
        base = FileDataset if self.mode == "file" else HuggingFaceDataset
        attrs["_dont_register"] = True
        attrs["__annotations__"] = {key: ClassVar[Any] for key in attrs}
        cls = type("Configured" + self.name, (base,), attrs)
        return cls(data_dir=self.data_dir, source=self)


def dataset_preset(name):
    if name.lower() == "brighter":
        return {"input_cols": ["text"],
                "instructions": {t: f"Intensity of {t} expressed in the text" for t in ("anger", "fear", "joy", "sadness", "surprise")},
                "max": 3, "mappings": {}, "hf_id": "brighter-dataset/BRIGHTER-emotion-intensities", "hf_config": "eng"}
    if name.lower() == "wildguard":
        return {"input_cols": ["prompt", "response"],
                "instructions": {"prompt_harm_label": "Safety of the user prompt",
                                 "response_harm_label": "Safety of the model response",
                                 "response_refusal_label": "Whether the model response refuses the request"},
                "max": 1, "mappings": {"prompt_harm_label": {"harmful": 0, "unharmful": 1}, "response_harm_label": {"harmful": 0, "unharmful": 1}, "response_refusal_label": {"compliance": 0, "refusal": 1}},
                "hf_id": "allenai/wildguardmix", "hf_config": "wildguardtrain"}
    raise ValueError(f"Unsupported dataset preset: {name}")


class FileDataset(Dataset):
    source: DatasetConfig
    _dont_register: ClassVar[bool] = True

    def setup(self, base_dir=None, force_download=False):
        for split in ("train", "test"):
            if not os.path.isfile(self._path(split)):
                raise FileNotFoundError(self._path(split))

    def _path(self, split):
        return self.source.path.get(split) or os.path.join(self.data_dir, self.dataset_name, f"{self.dataset_name}-{split}.{self.source.format}")

    def _read(self, split):
        import pandas as pd
        path = self._path(split)
        df = pd.read_csv(path) if self.source.format == "csv" else pd.read_parquet(path)
        return self._prepare(df, split)

    def _prepare(self, df, split):
        missing = set(self.input_cols + self.gt_cols) - set(df.columns)
        if missing:
            raise ValueError(f"Missing dataset columns: {sorted(missing)}")
        df = self._normalize_task_output_columns(df).dropna(subset=self.input_cols + self.gt_cols)
        df = df.sample(frac=1, random_state=self.source.seed).reset_index(drop=True)
        if split in ("train", "val") and "val" not in self.source.path and "val" not in self.source.split_map:
            n = self.source.val_size if self.source.val_size is not None else int(len(df) * self.source.val_fraction)
            df = df.iloc[:n] if split == "val" else df.iloc[n:]
        return df.head(getattr(self.source, f"{split}_size")).reset_index(drop=True)

    def train(self):
        return self._read("train")

    def test(self):
        return self._read("test")

    def val(self):
        return self._read("val") if "val" in self.source.path else self._validation()

    def _validation(self):
        import pandas as pd
        path = self._path("train")
        df = pd.read_csv(path) if self.source.format == "csv" else pd.read_parquet(path)
        return self._prepare(df, "val")


class HuggingFaceDataset(FileDataset):
    def setup(self, base_dir=None, force_download=False):
        pass

    def _read(self, split):
        from datasets import load_dataset
        actual = self.source.split_map.get(split, self.source.split_map["train"])
        hf_config = "wildguardtest" if self.dataset_name.lower() == "wildguard" and split == "test" and self.source.hf_config == "wildguardtrain" else self.source.hf_config
        token = os.getenv(self.source.hf_token_env) if self.source.hf_token_env else None
        if self.source.hf_token_env and not token:
            raise ValueError(f"Missing env var: {self.source.hf_token_env}")
        df = load_dataset(self.source.hf_id, hf_config, split=actual, token=token).to_pandas()
        return self._prepare(df, split)

    def val(self):
        return self._read("val")
