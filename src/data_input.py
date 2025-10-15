import os
from abc import ABC, abstractmethod
from typing import ClassVar

import pandas as pd
from datasets import load_dataset
from morphic import Registry, Typed


class Dataset(Typed, Registry, ABC):
  dataset_name: ClassVar[str]
  train_size: ClassVar[int]
  test_size: ClassVar[int]
  pred_col: ClassVar[str]
  gt_col: ClassVar[str]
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
  class SumEval(Dataset):
    dataset_name: ClassVar[str] = "SumEval"
    train_size: ClassVar[int] = 1000
    test_size: ClassVar[int] = 100
    pred_col: ClassVar[str] = "machine_summary"
    gt_col: ClassVar[str] = "reference_summary"
    
    @classmethod
    def setup(cls, base_dir: str):
      ## Load data:
      train: pd.DataFrame = load_dataset("sumeval", split="train").to_pandas()
      test: pd.DataFrame = load_dataset("sumeval", split="test").to_pandas()
      ## TODO: Flatten data, select models etc.
      ## Write train and test
      train.to_parquet(cls.train_path(base_dir))
      test.to_parquet(cls.test_path(base_dir))

  dataset = Dataset.get_subclass("sumeval")
  dataset.setup()
  dataset.train() ## Returns a DataFrame
  dataset.test() ## Returns a DataFrame
