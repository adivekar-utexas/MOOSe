"""Typed, stateless configuration inputs; no CLI parsing or persistent registry."""
from typing import Any, ClassVar, Dict, List, Optional, Set, Union

import litellm
from litellm.types.utils import is_decisions_model_mode
from slowburn import SlowBurnLLM

from morphic import Typed, validate
from pydantic import Field, field_validator, model_validator

from .data_input import FileDataset, HuggingFaceDataset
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


#: Model names treated as decision models regardless of LiteLLM's registry
#: (``--force-decisions``; temporary, for decision models LiteLLM does not list).
_FORCED_DECISION_MODELS: Set[str] = set()


def force_decision_models(*model_names: Optional[str]) -> List[str]:
    """Treat these model names as decision models for the rest of the process; returns the forced names."""
    names: List[str] = sorted({name for name in model_names if name})
    _FORCED_DECISION_MODELS.update(names)
    return names


@validate
def is_decision_model(*, model_name: str) -> bool:
    """Whether ``model_name`` is a LiteLLM decision model (e.g. ``typesafe/jev-latest``).

    Decision models are served by ``litellm.adecisions`` instead of chat
    completions, and can only fill the task role. Names passed to
    ``force_decision_models`` always count as decision models.
    """
    if model_name in _FORCED_DECISION_MODELS:
        return True
    try:
        model_info = litellm.get_model_info(model=model_name)
    except litellm.ModelNotMappedError:
        # A valid state, not a silent default: LiteLLM's registry lists every
        # decision model, so unmapped names (e.g. the proxy's
        # ``openai/deepseek-*`` relays) are chat models.
        return False
    return is_decisions_model_mode(model_info["mode"])


class LLMConfig(Typed):
    name: str
    # One env-var name, or a list of names served round-robin as separate endpoints.
    api_key_name: Union[str, List[str]] = "MOOSE_API_KEY"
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

    @field_validator("api_key_name")
    @classmethod
    def check_api_key_names(cls, value: Union[str, List[str]]) -> Union[str, List[str]]:
        names: List[str] = [value] if isinstance(value, str) else list(value)
        if len(names) == 0 or not all(name.isidentifier() for name in names) or len(set(names)) != len(names):
            raise ValueError(
                "api_key_name must be one environment-variable name or a non-empty list of distinct names")
        # A one-element list is the single-key form; keeps saved configs and eval fingerprints unchanged.
        return names[0] if len(names) == 1 else names

    @model_validator(mode="after")
    def check_values(self) -> "LLMConfig":
        if not self.name.strip():
            raise ValueError("Model name is required")
        if self.timeout <= 0 or self.max_tokens <= 0 or self.max_concurrent <= 0 or self.num_retries < 0:
            raise ValueError("Invalid LLM timeout, token, concurrency or retry limit")
        return self

    @property
    def api_key_names(self) -> List[str]:
        return [self.api_key_name] if isinstance(self.api_key_name, str) else list(self.api_key_name)

    def build(self) -> SlowBurnLLM:
        from .algo_builder import _require_env
        from slowburn import create_llm, CostLimit
        from concurry import RateLimit, RateLimitAlgorithm
        from .context_manager import SingleRunContext
        saved_config = SingleRunContext.safe_model_config(self.model_dump(mode="json"))
        keys: Dict[str, str] = {name: _require_env(name) for name in self.api_key_names}
        if self.input_cost_per_token is not None and self.output_cost_per_token is not None:
            litellm.register_model({self.name: {
                "input_cost_per_token": self.input_cost_per_token,
                "output_cost_per_token": self.output_cost_per_token,
            }})

        def key_limits() -> Dict[str, Any]:
            """Fresh concurrency/call limits; each key gets its own instances."""
            limits: Dict[str, Any] = {"concurrency": self.max_concurrent}
            requests = [RateLimit(key="requests", capacity=value, window=window,
                                  algorithm=RateLimitAlgorithm.GCRA)
                        for value, window in ((self.max_calls_5h, 18000), (self.max_calls_1w, 604800))
                        if value is not None]
            if requests:
                limits["requests"] = requests
            return limits

        limits: Dict[str, Any] = key_limits()
        if self.budget_5h_usd is not None:
            limits["budget"] = [CostLimit(budget_usd=self.budget_5h_usd, window=18000,
                                          algorithm=RateLimitAlgorithm.GCRA)]
        endpoints: Optional[List[Dict[str, Any]]] = None
        if len(keys) > 1:
            # One round-robin endpoint per key: concurrency and call limits apply per key,
            # while the global budget slot stays shared by the whole role.
            endpoints = [{"endpoint_id": name, "api_key": key, "limits": key_limits()}
                         for name, key in keys.items()]
        litellm_params: Dict[str, Any]
        if is_decision_model(model_name=self.name):
            # ``reasoning_effort`` / ``extra_body`` are chat-only parameters;
            # decision models (System One) do not accept them.
            litellm_params = {}
        elif "deepseek" in self.name.lower():
            # LiteLLM drops a top-level ``reasoning_effort`` for DeepSeek model
            # names because ``supports_reasoning`` is False for them and
            # slowburn sets ``litellm.drop_params = True``, so the param never
            # reaches the endpoint. ``extra_body`` bypasses that filter and is
            # merged into the request body verbatim, which the relay honors.
            litellm_params = {"extra_body": {"reasoning_effort": self.reasoning.value}}
        else:
            litellm_params = {"reasoning_effort": self.reasoning.value}
        pool = create_llm(model=self.name, api_key=None if endpoints else next(iter(keys.values())),
                          api_base=self.api_base, endpoints=endpoints,
                          backend="Asyncio", limits=limits, temperature=self.temperature,
                          timeout=self.timeout, max_tokens=self.max_tokens,
                          num_retries=self.num_retries,
                          litellm_params=litellm_params,
                          on_pricing_unavailable="warn")
        from .algo_builder import _stamp_prompt_suffix
        _stamp_prompt_suffix(pool, model_name=self.name, reasoning=self.reasoning != ReasoningLevel.NONE)
        object.__setattr__(pool, "_moose_model_config", saved_config)
        return pool


def default_dataset_tasks() -> Dict[str, Dict[str, Union[str, Dict[str, Union[str, int]]]]]:
    return {"task": {"task_name": "task", "task_description": "Describe the prediction task",
                     "gt_col": "label", "output_spec": {"type": "ordinal_int", "min_val": 0, "max_val": 1},
                     "mappings": {}, "loss": "accuracy"}}


def output_spec_from_config(config) -> TaskOutputSpec:
    params = dict(config)
    kind = params.pop("type", None)
    factories = {"ordinal_int": TaskOutputSpec.ordinal_int,
                 "ordinal_str": TaskOutputSpec.ordinal_str,
                 "categorical": TaskOutputSpec.categorical,
                 "float_range": TaskOutputSpec.float_range}
    if kind not in factories:
        raise ValueError(f"Unknown task output spec type: {kind}")
    return factories[kind](**params)


class DatasetConfig(Typed):
    mode: str = "file"
    name: str = "dataset"
    data_dir: str = "expt"
    input_cols: List[str] = Field(default_factory=lambda: ["text"])
    setup: Dict[str, Any] = Field(default_factory=dict)
    path: Dict[str, Optional[str]] = Field(default_factory=lambda: {"infer": None})
    format: str = "parquet"
    hf_id: Optional[str] = None
    hf_config: Optional[str] = None
    hf_api_key: Optional[str] = None
    hf_split_configs: Dict[str, str] = Field(default_factory=dict)
    require_login: bool = False
    force_download: bool = False
    split_map: Dict[str, str] = Field(default_factory=lambda: {"train": "train", "test": "test"})
    tasks: Any = Field(default_factory=default_dataset_tasks)
    train_size: Optional[int] = None
    test_size: Optional[int] = None
    val_size: Optional[int] = None
    val_fraction: float = 0.2
    seed: int = 42

    @model_validator(mode="before")
    @classmethod
    def unpack_setup(cls, values) -> object:
        if not isinstance(values, dict):
            return values
        values = dict(values)
        if values.get("mode") == "hf":
            values["mode"] = "huggingface"
        setup = values.get("setup", {})
        if not isinstance(setup, dict):
            raise ValueError("dataset.setup must be a mapping")
        allowed = {"data_dir", "force_download", "seed"}
        allowed |= ({"hf_id", "hf_config", "hf_api_key", "hf_split_configs", "require_login", "split_map"}
                    if values.get("mode", "file") == "huggingface" else {"path", "format"})
        unknown = set(setup) - allowed
        if unknown:
            raise ValueError(f"Invalid dataset.setup parameter(s): {', '.join(sorted(unknown))}")
        for key, value in setup.items():
            if key in values and values[key] != value:
                raise ValueError(f"Conflicting dataset setup parameter: {key}")
            values[key] = value
        return values

    @model_validator(mode="after")
    def check_source(self) -> "DatasetConfig":
        if self.mode not in ("file", "huggingface") or self.format not in ("csv", "parquet"):
            raise ValueError("Dataset mode must be file/hf/huggingface and format csv/parquet")
        if self.mode == "huggingface" and not self.hf_id:
            raise ValueError("huggingface mode requires hf_id")
        if self.hf_api_key is not None and not self.hf_api_key.isidentifier():
            raise ValueError("hf_api_key must be an environment-variable name, not a token")
        if not self.name.strip() or not self.input_cols:
            raise ValueError("Dataset name and input_cols must be nonempty")
        if not 0 <= self.val_fraction < 1 or any(v is not None and v < 0 for v in (self.train_size, self.test_size, self.val_size)):
            raise ValueError("Invalid dataset split size/fraction")
        self.task_entries()
        return self

    def task_entries(self) -> List[Dict[object, object]]:
        raw = self.tasks
        items = raw.items() if isinstance(raw, dict) else enumerate(raw)
        entries = []
        for key, item in items:
            where = f"dataset.tasks[{key}]"
            if not isinstance(item, dict):
                raise ValueError(f"{where} must be a mapping with task_name, task_description and gt_col; got {item!r}")
            item = dict(item)
            if isinstance(raw, dict):
                item.setdefault("task_name", key)
            missing = [f for f in ("task_name", "task_description", "gt_col") if not item.get(f)]
            if missing:
                raise ValueError(f"{where} is missing required field(s): {', '.join(missing)}")
            entries.append(item)
        if not entries:
            raise ValueError("dataset.tasks must contain explicit task metadata")
        names = [e["task_name"] for e in entries]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate dataset task names")
        return entries

    def build(self) -> Union[FileDataset, HuggingFaceDataset]:
        entries = self.task_entries()
        specs = {}
        for entry in entries:
            if not entry.get("output_spec"):
                raise ValueError(f"dataset.tasks[{entry['task_name']}] requires output_spec")
            specs[entry["task_name"]] = output_spec_from_config(entry["output_spec"])
        attrs = {"dataset_name": self.name, "input_cols": list(self.input_cols),
                 "gt_cols": [e["gt_col"] for e in entries],
                 "tasks": [Task(task_name=e["task_name"], gt_col=e["gt_col"],
                                task_description=e["task_description"], task_instruction="") for e in entries],
                 "task_losses": {e["task_name"]: e.get("loss", "accuracy") for e in entries},
                 "task_output_specs": specs,
                 "task_output_mappings": {e["task_name"]: e["mappings"] for e in entries if e.get("mappings")},
                 "_dont_register": True}
        attrs["__annotations__"] = {key: ClassVar[Any] for key in attrs}
        base = FileDataset if self.mode == "file" else HuggingFaceDataset
        cls = type("Configured" + self.name, (base,), attrs)
        return cls(data_dir=self.data_dir, source=self)

class InferenceArgs(Typed):
    """Single-model inference settings; null size retains every input row."""

    task_llm: Optional[LLMConfig] = None
    infer_size: Optional[float] = Field(None, gt=0, allow_inf_nan=False)
    seed: int = Field(42, ge=0)

    @field_validator("infer_size", mode="before")
    @classmethod
    def reject_boolean_size(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError(f"infer_size must be a fraction or integral count, received {value!r}")
        return value

    @model_validator(mode="after")
    def check_size(self) -> "InferenceArgs":
        if self.infer_size is not None and self.infer_size > 1 and not self.infer_size.is_integer():
            raise ValueError(f"infer_size must be a fraction <= 1 or integral count, received {self.infer_size}")
        return self
