import ast
import os
from typing import ClassVar, List

import pandas as pd
from datasets import load_dataset
from dotenv import load_dotenv
from huggingface_hub import login

from src.prompt_moo.data_input import Dataset

load_dotenv("_env")


class SummEval(Dataset):
    dataset_name: ClassVar[str] = "SummEval"
    train_size: ClassVar[int] = 160
    test_size: ClassVar[int] = 480
    pred_cols: ClassVar[List[str]] = ["machine_summary", "text"]
    gt_cols: ClassVar[List[str]] = ["fluency", "relevance", "coherence", "consistency"]
    base_file_path: ClassVar[str] = "./cleaned_df.csv"

    @classmethod
    def setup(cls, base_dir: str):
        ## Load data:
        df = pd.read_csv(cls.base_file_path)

        def parse_annotation(s):
            d = ast.literal_eval(s)
            return [d.get(col, None) for col in cls.gt_cols]

        gt_values = df["expert_annotation"].apply(parse_annotation).tolist()
        gt_df = pd.DataFrame(gt_values, columns=cls.gt_cols).apply(
            pd.to_numeric, errors="coerce"
        )

        df = pd.concat([df, gt_df], axis=1)

        cols_to_keep = cls.pred_cols + cls.gt_cols
        df = df[cols_to_keep]

        df = df.sample(frac=1, random_state=cls.seed).reset_index(drop=True)
        train_df = df.iloc[: cls.train_size].reset_index(drop=True)
        test_df = df.iloc[cls.train_size : cls.train_size + cls.test_size].reset_index(
            drop=True
        )

        os.makedirs(os.path.join(base_dir, cls.dataset_name), exist_ok=True)

        train_df.to_parquet(cls.train_path(base_dir))
        test_df.to_parquet(cls.test_path(base_dir))

        print(
            f"Saved train ({cls.train_size}) and test ({cls.test_size}) splits to {base_dir}/{cls.dataset_name}."
        )


class WildGuard(Dataset):
    dataset_name: ClassVar[str] = "WildGuard"
    train_size: ClassVar[int] = 500
    test_size: ClassVar[int] = 500
    pred_cols: ClassVar[List[str]] = ["prompt", "response"]
    gt_cols: ClassVar[List[str]] = [
        "prompt_harm_label",
        "response_harm_label",
        "response_refusal_label",
    ]
    api_key: ClassVar[str] = os.getenv("HF_TOKEN")

    @classmethod
    def setup(cls, base_dir: str):
        print(cls.api_key)
        login(token=cls.api_key)

        train = load_dataset("allenai/wildguardmix", "wildguardtrain")[
            "train"
        ].to_pandas()
        test = load_dataset("allenai/wildguardmix", "wildguardtest")["test"].to_pandas()

        cols_to_keep = cls.pred_cols + cls.gt_cols
        train_df = train[cols_to_keep]
        test_df = test[cols_to_keep]

        ## Drop rows as some entries are NaN
        train_df = train_df.dropna().reset_index(drop=True)
        test_df = test_df.dropna().reset_index(drop=True)

        train_df = train_df.sample(frac=1, random_state=cls.seed).reset_index(drop=True)
        test_df = test_df.sample(frac=1, random_state=cls.seed).reset_index(drop=True)

        train_df = train_df.head(cls.train_size)
        test_df = test_df.head(cls.test_size)

        os.makedirs(os.path.join(base_dir, cls.dataset_name), exist_ok=True)

        train_df.to_parquet(cls.train_path(base_dir))
        test_df.to_parquet(cls.test_path(base_dir))

        print(
            f"WildGuard: Saved train ({cls.train_size}) and test ({len(test_df)}) splits to {base_dir}/{cls.dataset_name}."
        )


if __name__ == "__main__":
    dataset = Dataset.of("WildGuard", data_dir="./")
    # dataset.setup()
    train = dataset.train()
    test = dataset.test()
    print(train.info())
    print('=' * 100)
    print(train.head())
