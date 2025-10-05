import os, time
import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
from morphic import Registry, AutoEnum

"""
DataSet => List[DataInput]
Data Input => Each sample point from the data
"""
class Dataset(Registry, ABC):
  def __init__(self, file_path: str):
    self.file_path = file_path
    # self.file_type = file_type

  @abstractmethod
  def get_data(self) -> list[dict]:
    pass

  def head(self, limit: int = 5):
    pass

  def __getitem__(self, index: int):
    pass


class ParquetDataset(Dataset):
  aliases = ["parquet", "par"]
  def __init__(self, file_path: str, target_variables: list[str], dependent_variables: list[str]):
    super().__init__(file_path)
    self.target_variables = target_variables
    self.dependent_variables = dependent_variables

  def get_data(self) -> list[dict]:
    df = pd.read_parquet(self.file_path)
    data = []
    for idx, row in df.iterrows():
      sample = {"dependent_variables": {}, "target_variables": {}, "forget_this_variable": {}}
      for col in df.columns:
        if col in self.target_variables:
          sample["target_variables"][col] = row[col]
        elif col in self.dependent_variables:
          sample["dependent_variables"][col] = row[col]
        else: sample["forget_this_variable"][col] = row[col]
      data.append(sample)
    return data

  def head(self, limit: int = 5):
    return self.get_data()[:limit]

  def __getitem__(self, idx : int):
    return self.get_data()[idx]

class CSVDataset(Dataset):
  aliases = ["csv", "comma"]
  def __init__(self, file_path: str, target_variables: list[str], dependent_variables: list[str]):
    super().__init__(file_path)
    self.target_variables = target_variables
    self.dependent_variables = dependent_variables

  def get_data(self) -> list[dict]:
    df = pd.read_csv(self.file_path)
    data = []
    for idx, row in df.iterrows():
      sample = {"dependent_variables": {}, "target_variables": {}, "forget_this_variable": {}}
      for col in df.columns:
        if col in self.target_variables:
          sample["target_variables"][col] = row[col]
        elif col in self.dependent_variables:
          sample["dependent_variables"][col] = row[col]
        else: sample["forget_this_variable"][col] = row[col]
      data.append(sample)
    return data

  def head(self, limit: int = 5):
    return self.get_data()[:limit]

  def __getitem__(self, idx : int):
    return self.get_data()[idx]

if __name__ == "__main__":
  file_path_parquet = r"../Data/test_df.csv"

  #df = pd.read_parquet(file_path_parquet)
  #print(df.columns)

  dataset = Dataset.of(
    "csv",
    file_path=file_path_parquet,
    target_variables=['fluency', 'coherence', 'consistency', 'relevance'],
    dependent_variables=['machine_summary', 'text']
  )

  data = dataset.head()

  i = 0
  for data_point in data:
    print(f"Data Point {i + 1}")
    for k, v in data_point.items():
      print(f"{k}: {v}")
    print("\n")
    i += 1