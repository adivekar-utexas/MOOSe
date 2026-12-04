"""
PromptMOO: Multi-Objective Prompt Optimization Framework

This package provides a modular framework for optimizing prompts across multiple objectives
using algorithms like OPRO, GPO, and TextGrad.

Key Components:
- algorithm: Core optimization algorithms (OPRO, GPO, TextGrad)
- config: Centralized configuration system (moose_config)
- data_structures: Immutable data classes (Task, Batch, PredictionResult, etc.)
- task_predictor: Generate predictions using task LLM
- loss_computer: Compute numeric and textual feedback
- gradient_computer: Generate textual gradients from feedback
- prompt_optimizer: Update prompts based on gradients
- observability: Structured logging and output management
"""

from importlib import import_module
from typing import Dict, Tuple

# Keep initialization and CLI help independent of the network-capable model stack.
_EXPORT_GROUPS: Dict[str, Tuple[str, ...]] = {
    "algorithm": (
        "OPRO", "GPO", "PE2", "TextGrad", "EmoPromptSingleRunContext",
        "GPOSingleRunContext", "OPROSingleRunContext", "TextGradSingleRunContext",
    ),
    "config": ("LLM_CONFIGS", "MOOSeConfig", "MOOSeDefaults", "moose_config", "temp_config"),
    "algo_builder": ("AlgorithmBuilder",),
    "context_manager": ("SingleRunContext",),
    "data_input": ("Dataset",),

    "data_structures": (
        "AlgoMetricSeries", "Batch", "CombinedFeedback", "DatasetSample", "NumericFeedback",
        "OptimizerResult", "PredictionResult", "StepMetricResult", "Task", "TextGradient", "TextualFeedback",
    ),
    "gradient_computer": ("GradientComputer", "StandardGradientComputer"),
    "loss_computer": ("LossComputer", "TaskLevelLossComputer"),
    "metrics": ("F1", "LCE", "Accuracy", "Metric", "Precision", "Recall"),
    "observability": ("ObservabilityManager",),
    "prompt_algorithm": ("PromptAlgorithm",),
    "prompt_optimizer": ("LLMBasedOptimizer", "PromptOptimizer"),
    "prompt_template": ("PromptTemplate",),
    "prompt_trajectory": ("PromptTrajectory", "TrajectoryElement"),
    "task_output_spec": ("TaskOutputSpec",),
    "task_predictor": ("DecisionTaskPredictor", "StandardTaskPredictor", "TaskPredictor"),
}
_EXPORT_MODULES: Dict[str, str] = {
    name: module for module, names in _EXPORT_GROUPS.items() for name in names
}

__all__ = [
    # Algorithms
    "PromptAlgorithm",
    "OPRO",
    "GPO",
    "TextGrad",
    "PE2",
    # "COPLE",
    # "Cople",
    # "CopleInfluentialTokens",
    # "CopleOptimizer",
    # "CopleGradientComputer",
    # Configuration
    "moose_config",
    "temp_config",
    "MOOSeConfig",
    "MOOSeDefaults",
    "LLMBuilder",
    "AlgorithmBuilder",
    # Data structures
    "Task",
    "DatasetSample",
    "Batch",
    "PredictionResult",
    "NumericFeedback",
    "TextualFeedback",
    "CombinedFeedback",
    "TextGradient",
    "OptimizerResult",
    # Pipeline components (base + shared)
    "TaskPredictor",
    "StandardTaskPredictor",
    "DecisionTaskPredictor",
    "LossComputer",
    "TaskLevelLossComputer",
    "GradientComputer",
    "StandardGradientComputer",
    "PromptOptimizer",
    "LLMBasedOptimizer",
    # Supporting
    "Dataset",
    "Metric",
    "Accuracy",
    "F1",
    "Precision",
    "Recall",
    "LCE",
    "PromptTemplate",
    "ObservabilityManager",
    "PromptTrajectory",
    "TrajectoryElement",
    "TaskOutputSpec",
    # Run contexts
    "SingleRunContext",
    "GPOSingleRunContext",
    "OPROSingleRunContext",
    "TextGradSingleRunContext",
    "EmoPromptSingleRunContext",
]

def __getattr__(name: str) -> object:
    if name == "LLMBuilder":
        return __getattr__("AlgorithmBuilder")
    if name not in _EXPORT_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if name == "OptimizerResult":
        import_module(".prompt_template", __name__)
    exported: object = getattr(import_module(f".{_EXPORT_MODULES[name]}", __name__), name)
    globals()[name] = exported
    return exported
