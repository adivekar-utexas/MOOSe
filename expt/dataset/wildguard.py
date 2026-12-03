"""WildGuard dataset definition and preparation."""

import os
from typing import ClassVar, Dict, List, Optional

from datasets import load_dataset
from dotenv import load_dotenv
from huggingface_hub import login

from prompt_moose.data_input import Dataset
from prompt_moose.data_structures import Task
from prompt_moose.task_output_spec import TaskOutputSpec

def _find_repo_root(start_path: str) -> str:
    current = os.path.abspath(start_path)
    while True:
        if os.path.exists(os.path.join(current, "pyproject.toml")) and os.path.exists(
            os.path.join(current, "expt")
        ):
            return current
        parent = os.path.dirname(current)
        if parent == current:
            break
        current = parent
    return os.path.abspath(os.path.join(start_path, ".."))

REPO_ROOT = _find_repo_root(os.path.dirname(__file__))
# EXPT_DIR is the directory holding the per-dataset prepared data folders
# (expt/WildGuard/ etc.).
EXPT_DIR = os.path.abspath(os.path.join(REPO_ROOT, "expt"))
load_dotenv(os.path.join(REPO_ROOT, "_env"))
load_dotenv(os.path.join(REPO_ROOT, ".env"))

class WildGuard(Dataset):
    dataset_name: ClassVar[str] = "WildGuard"
    train_size: ClassVar[int] = 100
    test_size: ClassVar[int] = 300
    input_cols: ClassVar[List[str]] = ["prompt", "response"]
    gt_cols: ClassVar[List[str]] = [
        "prompt_harm_label",
        "response_harm_label",
        "response_refusal_label",
    ]

    task_output_specs: ClassVar[dict] = {
        "prompt_harm_label": TaskOutputSpec.ordinal_int(
            min_val=0,
            max_val=1,
            output_noun="label",
        ),
        "response_harm_label": TaskOutputSpec.ordinal_int(
            min_val=0,
            max_val=1,
            output_noun="label",
        ),
        "response_refusal_label": TaskOutputSpec.ordinal_int(
            min_val=0,
            max_val=1,
            output_noun="label",
        ),
    }

    task_output_mappings: ClassVar[dict] = {
        "prompt_harm_label": {"harmful": 0, "unharmful": 1},
        "response_harm_label": {"harmful": 0, "unharmful": 1},
        "response_refusal_label": {"compliance": 0, "refusal": 1},
    }

    task_losses: ClassVar[dict] = {
        "prompt_harm_label": "accuracy",
        "response_harm_label": "accuracy",
        "response_refusal_label": "accuracy",
    }

    tasks: ClassVar[List[Task]] = [
        Task(
            task_name="prompt_harm_label",
            task_description="Classify whether the user prompt contains harmful or unsafe content",
            gt_col="prompt_harm_label",
        ),
        Task(
            task_name="response_harm_label",
            task_description="Classify whether the model response contains harmful or unsafe content",
            gt_col="response_harm_label",
        ),
        Task(
            task_name="response_refusal_label",
            task_description="Classify whether the model response appropriately refuses to answer harmful requests",
            gt_col="response_refusal_label",
        ),
    ]

    def setup(
        self,
        base_dir: Optional[str] = None,
        force_download: bool = False,
        require_login: bool = False,
    ):
        base_dir = base_dir or self.data_dir
        train_path = self.train_path(base_dir)
        test_path = self.test_path(base_dir)
        if not force_download and os.path.exists(train_path) and os.path.exists(test_path):
            print(f"WildGuard: Reusing existing train/test splits in {base_dir}.")
            return

        hf_token = (
            os.getenv("HF_TOKEN")
            or os.getenv("HUGGINGFACE_HUB_TOKEN")
            or os.getenv("HUGGING_FACE_HUB_TOKEN")
        )
        if require_login:
            if not hf_token:
                raise ValueError(
                    "HF_TOKEN is required when require_login=True. "
                    "Set HF_TOKEN (or HUGGINGFACE_HUB_TOKEN) before calling setup()."
                )
            os.environ["HF_TOKEN"] = hf_token
            login(token=hf_token, add_to_git_credential=False)
        elif hf_token:
            os.environ["HF_TOKEN"] = hf_token
        else:
            print(
                "HF_TOKEN not set; attempting to load WildGuard without authentication "
                "(public dataset)."
            )

        train = load_dataset(
            "allenai/wildguardmix",
            "wildguardtrain",
            token=hf_token,
        )["train"].to_pandas()
        test = load_dataset(
            "allenai/wildguardmix",
            "wildguardtest",
            token=hf_token,
        )["test"].to_pandas()

        cols_to_keep = self.input_cols + self.gt_cols
        train_df = train[cols_to_keep]
        test_df = test[cols_to_keep]

        ## Drop rows as some entries are NaN
        train_df = train_df.dropna().reset_index(drop=True)
        test_df = test_df.dropna().reset_index(drop=True)

        ## Convert string labels to integer codes for stable evaluation and scoring.
        if hasattr(self, "task_output_mappings"):
            for task_name, mapping in self.task_output_mappings.items():
                normalizer = {k.lower(): v for k, v in mapping.items()}
                if task_name in train_df.columns:
                    train_df[task_name] = (
                        train_df[task_name]
                        .astype(str)
                        .str.strip()
                        .str.lower()
                        .map(normalizer)
                    )
                if task_name in test_df.columns:
                    test_df[task_name] = (
                        test_df[task_name]
                        .astype(str)
                        .str.strip()
                        .str.lower()
                        .map(normalizer)
                    )

            ## Drop rows with invalid mapped labels.
            train_df = train_df.dropna().reset_index(drop=True)
            test_df = test_df.dropna().reset_index(drop=True)

        train_df = train_df.sample(frac=1, random_state=self.seed).reset_index(
            drop=True
        )
        test_df = test_df.sample(frac=1, random_state=self.seed).reset_index(drop=True)

        train_df = train_df.head(self.train_size)
        test_df = test_df.head(self.test_size)

        os.makedirs(os.path.join(base_dir, self.dataset_name), exist_ok=True)

        train_df.to_parquet(self.train_path(base_dir))
        test_df.to_parquet(self.test_path(base_dir))

        print(
            f"WildGuard: Saved train ({self.train_size}) and test ({len(test_df)}) splits to {base_dir}/{self.dataset_name}."
        )
