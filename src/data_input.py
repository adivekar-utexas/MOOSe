import os, ast
from abc import ABC, abstractmethod
from typing import ClassVar
from dotenv import load_dotenv

import pandas as pd
from typing import List
from morphic import Registry, Typed

load_dotenv("_env")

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
  dataset = Dataset.get_subclass("WildGuard")
  dataset.setup(base_dir="../expt/")
  train = dataset.train(base_dir="../expt/") ## Returns a DataFrame
  test = dataset.test(base_dir="../expt/") ## Returns a DataFrame
  print(train.info())
  print(test.info())
