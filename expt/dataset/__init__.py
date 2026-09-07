"""PromptMOO experiment dataset definitions.

This package lives in ``expt/dataset/`` and owns the dataset preparation code.
The prepared data files sit next to it under ``expt/``:

- ``expt/SummEval/``   — SummEval-train.parquet, SummEval-test.parquet, cleaned_df.csv
- ``expt/WildGuard/``  — WildGuard-train.parquet, WildGuard-test.parquet
- ``expt/BRIGHTER/``   — BRIGHTER-train.parquet, BRIGHTER-test.parquet

The package is intentionally named ``dataset`` (singular) so that it does not
shadow the third-party Hugging Face ``datasets`` library when ``expt/`` is on
``sys.path`` (pytest's ``pythonpath = ["src", "expt"]`` does exactly that).
"""

from .brighter import BRIGHTER
from .summeval import SummEval
from .wildguard import WildGuard

__all__ = ["BRIGHTER", "SummEval", "WildGuard"]
