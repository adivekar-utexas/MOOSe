"""BRIGHTER dataset definition and preparation."""

import os
from typing import ClassVar, List, Optional

from datasets import load_dataset

from prompt_moo.data_input import Dataset
from prompt_moo.data_structures import Task
from prompt_moo.task_output_spec import TaskOutputSpec


class BRIGHTER(Dataset):
    dataset_name: ClassVar[str] = "BRIGHTER"
    train_size: ClassVar[int] = 2768
    test_size: ClassVar[int] = 2767
    input_cols: ClassVar[List[str]] = ["text"]
    gt_cols: ClassVar[List[str]] = [
        "anger",
        "fear",
        "joy",
        "sadness",
        "surprise",
    ]

    input_col_labels: ClassVar[dict] = {
        "text": "Text",
    }

    evaluation_directive: ClassVar[str] = (
        "Evaluate the emotion intensities in the Text"
    )

    task_output_specs: ClassVar[dict] = {
        "anger": TaskOutputSpec.ordinal_int(
            min_val=0,
            max_val=3,
            format_fn=lambda self: f"integer from {self.min_val} (none) to {self.max_val} (most intense)",
        ),
        "fear": TaskOutputSpec.ordinal_int(
            min_val=0,
            max_val=3,
            format_fn=lambda self: f"integer from {self.min_val} (none) to {self.max_val} (most intense)",
        ),
        "joy": TaskOutputSpec.ordinal_int(
            min_val=0,
            max_val=3,
            format_fn=lambda self: f"integer from {self.min_val} (none) to {self.max_val} (most intense)",
        ),
        "sadness": TaskOutputSpec.ordinal_int(
            min_val=0,
            max_val=3,
            format_fn=lambda self: f"integer from {self.min_val} (none) to {self.max_val} (most intense)",
        ),
        "surprise": TaskOutputSpec.ordinal_int(
            min_val=0,
            max_val=3,
            format_fn=lambda self: f"integer from {self.min_val} (none) to {self.max_val} (most intense)",
        ),
    }

    task_output_formats: ClassVar[dict] = {
        "anger": "0|1|2|3",
        "fear": "0|1|2|3",
        "joy": "0|1|2|3",
        "sadness": "0|1|2|3",
        "surprise": "0|1|2|3",
    }

    prompt_prefix: ClassVar[str] = (
        "Evaluate the emotion intensities in the text. "
        "Output JSON with intensity scores. Do NOT include reasoning or explanations. "
        "Each task score should contain a single integer."
    )

    task_losses: ClassVar[dict] = {
        "anger": "accuracy",
        "fear": "accuracy",
        "joy": "accuracy",
        "sadness": "accuracy",
        "surprise": "accuracy",
    }

    tasks: ClassVar[List[Task]] = [
        Task(
            task_name="anger",
            task_description="Evaluate the intensity of anger expressed in the text",
            task_instruction="Rate anger intensity from 0 (none) to 3 (most intense).",
            gt_col="anger",
        ),
        Task(
            task_name="fear",
            task_description="Evaluate the intensity of fear expressed in the text",
            task_instruction="Rate fear intensity from 0 (none) to 3 (most intense).",
            gt_col="fear",
        ),
        Task(
            task_name="joy",
            task_description="Evaluate the intensity of joy expressed in the text",
            task_instruction="Rate joy intensity from 0 (none) to 3 (most intense).",
            gt_col="joy",
        ),
        Task(
            task_name="sadness",
            task_description="Evaluate the intensity of sadness expressed in the text",
            task_instruction="Rate sadness intensity from 0 (none) to 3 (most intense).",
            gt_col="sadness",
        ),
        Task(
            task_name="surprise",
            task_description="Evaluate the intensity of surprise expressed in the text",
            task_instruction="Rate surprise intensity from 0 (none) to 3 (most intense).",
            gt_col="surprise",
        ),
    ]

    def setup(self, base_dir: Optional[str] = None, force_download: bool = False):
        base_dir = base_dir or self.data_dir
        train_path = self.train_path(base_dir)
        test_path = self.test_path(base_dir)
        if not force_download and os.path.exists(train_path) and os.path.exists(test_path):
            print(f"BRIGHTER: Reusing existing train/test splits in {base_dir}.")
            return

        # Load BRIGHTER dataset from Hugging Face
        print("Loading BRIGHTER dataset from Hugging Face...")

        # Load train and test splits for English
        train_data = load_dataset(
            "brighter-dataset/BRIGHTER-emotion-intensities", "eng", split="train"
        )
        test_data = load_dataset(
            "brighter-dataset/BRIGHTER-emotion-intensities", "eng", split="test"
        )

        # Convert to pandas
        train_df = train_data.to_pandas()
        test_df = test_data.to_pandas()

        # Keep only necessary columns
        cols_to_keep = self.input_cols + self.gt_cols
        train_df = train_df[cols_to_keep]
        test_df = test_df[cols_to_keep]

        # Drop any rows with NaN
        train_df = train_df.dropna().reset_index(drop=True)
        test_df = test_df.dropna().reset_index(drop=True)

        # Shuffle
        train_df = train_df.sample(frac=1, random_state=self.seed).reset_index(
            drop=True
        )
        test_df = test_df.sample(frac=1, random_state=self.seed).reset_index(drop=True)

        # Save to parquet
        os.makedirs(os.path.join(base_dir, self.dataset_name), exist_ok=True)
        train_df.to_parquet(self.train_path(base_dir))
        test_df.to_parquet(self.test_path(base_dir))

        print(
            f"BRIGHTER: Saved train ({len(train_df)}) and test ({len(test_df)}) splits to {base_dir}/{self.dataset_name}."
        )
