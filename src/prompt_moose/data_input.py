import os


def __getattr__(name):
    if name == "DatasetConfig":
        from . import runtime_config
        return getattr(runtime_config, name)
    raise AttributeError(name)


from abc import ABC, abstractmethod
from typing import ClassVar, Dict, List, Optional

import pandas as pd
from morphic import Registry, Typed, validate
from morphic.typed import format_exception_msg

from .task_output_spec import TaskOutputSpec


class Dataset(Typed, Registry, ABC):
    _allow_subclass_override = True

    dataset_name: ClassVar[str]
    train_size: ClassVar[int]
    test_size: ClassVar[int]
    input_cols: ClassVar[List[str]]
    gt_cols: ClassVar[List[str]]
    seed: ClassVar[int] = 42

    # Per-task output specifications.  Maps task_name -> TaskOutputSpec.
    # Drives the JSON format example, natural-language description, and
    # num_classes for metrics.  Task iteration order follows this dict's
    # insertion order (which must match Dataset.tasks ordering).
    task_output_specs: ClassVar[Dict[str, TaskOutputSpec]] = {}

    # Optional fixed label-to-integer mappings for string-valued ground truths.
    # When present, Dataset.train()/test() will normalize string labels to integers.
    task_output_mappings: ClassVar[Dict[str, Dict[str, int]]] = {}

    # Maps task_name -> loss metric name (e.g., "accuracy", "f1").
    task_losses: ClassVar[Dict[str, str]] = {}

    data_dir: str

    #: Fraction of the train file held out as the validation split when the
    #: dataset has no dedicated validation source.
    val_fraction: ClassVar[float] = 0.2

    @abstractmethod
    def setup(self, base_dir: Optional[str] = None, force_download: bool = False):
        pass

    def _train_rows(self) -> pd.DataFrame:
        """Seeded shuffle of the normalized train file (before the train/val split)."""
        path = self.train_path()
        try:
            df = pd.read_parquet(path, engine="pyarrow")
        except (IOError, OSError, FileNotFoundError) as e:
            raise IOError(
                f"Failed to read train parquet at {path!r}:\n{format_exception_msg(e)}"
            ) from e
        df = self._normalize_task_output_columns(df)
        return df.sample(frac=1, random_state=self.seed).reset_index(drop=True)

    def _val_count(self, n_rows: int) -> int:
        """Validation holdout size: ``val_fraction`` of the rows, at least 1 when 2+ rows exist."""
        count = int(n_rows * self.val_fraction)
        return max(count, 1) if n_rows >= 2 and self.val_fraction > 0 else count

    @validate
    def train_path(self, base_dir: Optional[str] = None) -> str:
        base_dir = base_dir or self.data_dir
        return os.path.join(
            base_dir, self.dataset_name, f"{self.dataset_name}-train.parquet"
        )

    @validate
    def test_path(self, base_dir: Optional[str] = None) -> str:
        base_dir = base_dir or self.data_dir
        return os.path.join(
            base_dir, self.dataset_name, f"{self.dataset_name}-test.parquet"
        )

    def _normalize_task_output_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize string-valued ground-truth columns using task_output_mappings."""
        if not isinstance(self.task_output_mappings, dict) or len(self.task_output_mappings) == 0:
            return df

        normalized_df = df.copy()
        task_columns = {task.task_name: task.gt_col for task in getattr(self, "tasks", [])}
        for task_name, mapping in self.task_output_mappings.items():
            column = task_columns.get(task_name, task_name)
            if column not in normalized_df.columns:
                continue
            if not isinstance(mapping, dict) or len(mapping) == 0:
                continue

            normalizer = {str(label).strip().lower(): code for label, code in mapping.items()}

            def _normalize_value(value: object) -> object:
                if value is None or pd.isna(value):
                    return pd.NA
                if isinstance(value, bool):
                    return pd.NA
                if isinstance(value, (int, float)):
                    return value
                text = str(value).strip()
                if text == "":
                    return pd.NA
                try:
                    return int(text)
                except ValueError:
                    pass
                try:
                    return float(text)
                except ValueError:
                    pass
                return normalizer.get(text.lower(), pd.NA)

            normalized_df[column] = normalized_df[column].apply(_normalize_value)

        # If the dataset was saved with string labels and mapping exists, drop rows
        # that could not be normalized into valid numeric codes.
        drop_cols = [col for col in self.gt_cols if col in normalized_df.columns]
        if len(drop_cols) > 0:
            normalized_df = normalized_df.dropna(subset=drop_cols).reset_index(drop=True)
        return normalized_df

    def train(self) -> pd.DataFrame:
        """Train rows: the seeded shuffle minus the validation holdout (first ``val_fraction``)."""
        rows = self._train_rows()
        return rows.iloc[self._val_count(len(rows)):].reset_index(drop=True).head(self.train_size)

    def val(self) -> pd.DataFrame:
        """Validation holdout carved from the train file; disjoint from :meth:`train` rows."""
        rows = self._train_rows()
        return rows.iloc[:self._val_count(len(rows))].reset_index(drop=True)

    def test(self) -> pd.DataFrame:
        path = self.test_path()
        try:
            df = pd.read_parquet(path, engine="pyarrow")
        except (IOError, OSError, FileNotFoundError) as e:
            raise IOError(
                f"Failed to read test parquet at {path!r}:\n{format_exception_msg(e)}"
            ) from e
        df = self._normalize_task_output_columns(df)
        return (
            df.sample(frac=1, random_state=self.seed)
            .reset_index(drop=True)
            .head(self.test_size)
        )


class FileDataset(Dataset):
    source: Typed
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
    """Download configured HF splits into reusable, normalized Parquet files."""

    def setup(
        self,
        base_dir: Optional[str] = None,
        force_download: bool = False,
        require_login: Optional[bool] = None,
    ):
        """Prepare splits using configured HF sources and hf_api_key.

        Required login saves the configured token in the HF credential cache,
        not Git credentials. Sizes and validation holdout apply at read time.
        """
        from datasets import load_dataset

        if base_dir is not None and base_dir != self.data_dir:
            self.model_copy(update={"data_dir": base_dir}).setup(
                force_download=force_download, require_login=require_login
            )
            return
        force_download = force_download or self.source.force_download
        splits = list(self.source.split_map)
        if not {"train", "test"}.issubset(splits):
            raise ValueError("HF split_map must include train and test")
        pending = [split for split in splits
                   if force_download or not os.path.isfile(self._path(split))]
        if not pending:
            return
        token = os.getenv(self.source.hf_api_key) if self.source.hf_api_key else None
        if self.source.hf_api_key and not token:
            raise ValueError(f"Missing env var: {self.source.hf_api_key}")
        login_required = self.source.require_login if require_login is None else require_login
        if login_required and not token:
            raise ValueError("A Hugging Face token is required when require_login=True; set hf_api_key to its environment-variable name")
        if login_required:
            from huggingface_hub import login
            login(token=token, add_to_git_credential=False)

        for split in pending:
            config = self.source.hf_split_configs.get(split, self.source.hf_config)
            kwargs = {"split": self.source.split_map[split], "token": token}
            if force_download:
                kwargs["download_mode"] = "force_redownload"
            df = load_dataset(self.source.hf_id, config, **kwargs).to_pandas()
            cols = list(dict.fromkeys(self.input_cols + self.gt_cols))
            missing = set(cols) - set(df.columns)
            if missing:
                raise ValueError(f"Missing dataset columns: {sorted(missing)}")
            df = self._normalize_task_output_columns(df[cols]).dropna(subset=cols)
            df = df.sample(frac=1, random_state=self.source.seed).reset_index(drop=True)
            path = self._path(split)
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            df.to_parquet(path, index=False)

    def _path(self, split):
        return os.path.join(self.data_dir, self.dataset_name,
                            f"{self.dataset_name}-{split}.parquet")

    def _read(self, split):
        if split == "val" and "val" not in self.source.split_map:
            return self._validation()
        if not os.path.isfile(self._path(split)):
            self.setup()
        return self._prepare(pd.read_parquet(self._path(split)), split)

    def _validation(self):
        if not os.path.isfile(self._path("train")):
            self.setup()
        return self._prepare(pd.read_parquet(self._path("train")), "val")

    def val(self):
        return self._read("val")
