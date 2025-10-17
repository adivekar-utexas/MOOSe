import os, ast
from abc import ABC, abstractmethod
from typing import ClassVar

import pandas as pd
from typing import List
from datasets import load_dataset
from morphic import Registry, Typed


class Dataset(Typed, Registry, ABC):
  dataset_name: ClassVar[str]
  train_size: ClassVar[int]
  test_size: ClassVar[int]
  pred_cols: ClassVar[List[str]]
  gt_cols: ClassVar[List[str]]
  seed: ClassVar[int] = 42

  @classmethod
  @abstractmethod
  def setup(cls, base_dir: str):
    pass

  @classmethod
  def train_path(cls, base_dir: str) -> str:
    return f'{os.path.join(base_dir, cls.dataset_name)}/{cls.dataset_name}-train.parquet'

  @classmethod
  def test_path(cls, base_dir: str) -> str:
    return f'{os.path.join(base_dir, cls.dataset_name)}/{cls.dataset_name}-test.parquet'

  @classmethod
  def train(cls, base_dir: str) -> pd.DataFrame:
    return pd.read_parquet(cls.train_path(base_dir)).sample(frac=1, random_state=cls.seed).reset_index(drop=True).head(cls.train_size)
  
  @classmethod
  def test(cls, base_dir: str) -> pd.DataFrame:
    return pd.read_parquet(cls.test_path(base_dir)).sample(frac=1, random_state=cls.seed).reset_index(drop=True).head(cls.test_size)

if __name__ == "__main__":
  class SummEval(Dataset):
    dataset_name: ClassVar[str] = "SummEval"
    train_size: ClassVar[int] = 160
    test_size: ClassVar[int] = 480
    pred_cols: ClassVar[List[str]] = ["machine_summary", "text"]
    gt_cols: ClassVar[List[str]] = ["fluency", "relevance", "coherence", "consistency"]
    base_file_path : ClassVar[str] = "../expt/summeval/cleaned_df.csv"
    
    @classmethod
    def setup(cls, base_dir: str):
      ## Load data:
      df = pd.read_csv(cls.base_file_path)

      def parse_annotation(s):
        d = ast.literal_eval(s)
        return [d.get(col, None) for col in cls.gt_cols]

      gt_values = df['expert_annotation'].apply(parse_annotation).tolist()
      gt_df = pd.DataFrame(gt_values, columns = cls.gt_cols).apply(pd.to_numeric, errors='coerce')

      df = pd.concat([df, gt_df], axis=1)

      cols_to_keep = cls.pred_cols + cls.gt_cols
      df = df[cols_to_keep]

      df = df.sample(frac=1, random_state=cls.seed).reset_index(drop=True)
      train_df = df.iloc[:cls.train_size].reset_index(drop=True)
      test_df = df.iloc[cls.train_size:cls.train_size + cls.test_size].reset_index(drop=True)

      os.makedirs(os.path.join(base_dir, cls.dataset_name), exist_ok=True)

      train_df.to_parquet(cls.train_path(base_dir))
      test_df.to_parquet(cls.test_path(base_dir))

      print(f"Saved train ({cls.train_size}) and test ({cls.test_size}) splits to {base_dir}/{cls.dataset_name}.")

  dataset = Dataset.get_subclass("SummEval")
  # dataset.setup(base_dir="../expt/")
  train = dataset.train(base_dir="../expt/") ## Returns a DataFrame
  test = dataset.test(base_dir="../expt/") ## Returns a DataFrame
  print(train.info())
  print(test.info())
