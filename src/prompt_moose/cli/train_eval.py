"""Compatibility imports; implementations live in the individual command modules."""
from .eval import evaluate
from .train import load_training_config, train

__all__ = ["load_training_config", "train", "evaluate"]
