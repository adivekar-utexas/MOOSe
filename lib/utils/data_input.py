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


class ParquetDataset(Dataset):
  aliases = ["parquet", "par"]
  def __init__(self, file_path: str, target_variables: list[str]):
    super().__init__(file_path)
    self.target_variables = target_variables

  def get_data(self) -> list[dict]:
    df = pd.read_parquet(self.file_path)
    data = []
    for idx, row in df.iterrows():
      sample = {"dependent_variables": {}, "target_variables": {}}
      for col in df.columns:
        if col in self.target_variables:
          sample["target_variables"][col] = row[col]
        else: sample["dependent_variables"][col] = row[col]
      data.append(sample)
    return data

if __name__ == "__main__":
  file_path = r"../Data/cleaned_test_df.parquet"

  df = pd.read_parquet(file_path)
  print(df.columns)

  dataset = Dataset.of(
    "parquet",
    file_path=file_path,
    target_variables=['fluency', 'coherence', 'consistency', 'relevance']
  )

  data = dataset.get_data()[:5]

  i = 0
  for data_point in data:
    print(f"Data Point {i + 1}")
    for k, v in data_point.items():
      print(f"{k}: {v}")
    i += 1



