import pandas as pd
from abc import ABC, abstractmethod
from morphic import Registry, Typed
from typing import List, Dict, Any

"""
DataSet => List[DataInput]
expt Input => Each sample point from the data
"""
class Dataset(Typed, Registry, ABC):
  file_path: str

  @abstractmethod
  def get_data(self) -> List[Dict[str, Any]]:
    pass

  def head(self, limit: int = 5):
    pass

  def __getitem__(self, index: int):
    pass


class ParquetDataset(Dataset):
  aliases = ["parquet", "par"]
  target_variables: List[str]
  dependent_variables: List[str]

  def get_data(self) -> List[Dict[str, Any]]:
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
  target_variables: List[str]
  dependent_variables: List[str]

  def get_data(self) -> List[Dict[str, Any]]:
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

