import os
from abc import ABC, abstractmethod
from typing import ClassVar, Dict, List, Optional

import pandas as pd
from morphic import Registry, Typed
from morphic.typed import format_exception_msg


class Dataset(Typed, Registry, ABC):
    _allow_subclass_override = True

    dataset_name: ClassVar[str]
    train_size: ClassVar[int]
    test_size: ClassVar[int]
    input_cols: ClassVar[List[str]]
    gt_cols: ClassVar[List[str]]
    seed: ClassVar[int] = 42

    # Task output format specifications for dynamic prompt generation
    # Maps task_name -> output format string (e.g., "1|2|3|4|5" or '"option1" | "option2"')
    task_output_formats: ClassVar[dict] = {}

    # Human-readable labels for input columns used in the task LLM prompt.
    # Maps raw column name -> display label shown to the task LLM.
    # Subclasses MUST override this so the task prompt uses meaningful labels
    # instead of raw DataFrame column names.
    input_col_labels: ClassVar[Dict[str, str]] = {}

    # Dataset-specific prefix for the task LLM prompt skeleton.
    # Describes the high-level task (e.g., "Evaluate the summary.") and
    # output constraints (e.g., "Do NOT include reasoning.").
    prompt_prefix: ClassVar[str] = ""

    # Maps task_name -> loss metric name (e.g., "accuracy", "f1").
    # Used by the training loop to configure per-task loss computation.
    task_losses: ClassVar[Dict[str, str]] = {}

    # Maps task_name -> number of ordinal classes for that task.
    # Required by metrics that need to normalize predictions to probabilities
    # (e.g., LCE divides by num_classes to get a probability).
    # Subclasses MUST set this if they use ordinal-scale metrics.
    # Example: {"fluency": 5, "coherence": 5} for a 1-5 scale.
    num_classes: ClassVar[Dict[str, int]] = {}

    data_dir: str

    @classmethod
    @abstractmethod
    def setup(cls, base_dir: str):
        pass

    def train_path(self, base_dir: Optional[str] = None) -> str:
        base_dir = base_dir or self.data_dir
        return os.path.join(
            base_dir, self.dataset_name, f"{self.dataset_name}-train.parquet"
        )

    def test_path(self, base_dir: Optional[str] = None) -> str:
        base_dir = base_dir or self.data_dir
        return os.path.join(
            base_dir, self.dataset_name, f"{self.dataset_name}-test.parquet"
        )

    def train(self) -> pd.DataFrame:
        path = self.train_path()
        try:
            df = pd.read_parquet(path, engine="pyarrow")
        except (IOError, OSError, FileNotFoundError) as e:
            raise IOError(
                f"Failed to read train parquet at {path!r}:\n{format_exception_msg(e)}"
            ) from e
        return (
            df.sample(frac=1, random_state=self.seed)
            .reset_index(drop=True)
            .head(self.train_size)
        )

    def test(self) -> pd.DataFrame:
        path = self.test_path()
        try:
            df = pd.read_parquet(path, engine="pyarrow")
        except (IOError, OSError, FileNotFoundError) as e:
            raise IOError(
                f"Failed to read test parquet at {path!r}:\n{format_exception_msg(e)}"
            ) from e
        return (
            df.sample(frac=1, random_state=self.seed)
            .reset_index(drop=True)
            .head(self.test_size)
        )
