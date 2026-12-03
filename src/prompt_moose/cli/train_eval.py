"""Compatibility imports; implementations live in the individual command modules."""
from .train import load_training_config, train
from .eval import evaluate

__all__ = ["load_training_config", "train", "evaluate"]
