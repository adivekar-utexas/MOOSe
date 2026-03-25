"""
PromptMOO: Multi-Objective Prompt Optimization Framework

This package provides a modular framework for optimizing prompts across multiple objectives
using algorithms like OPRO, GPO, and TextGrad.

Key Components:
- algorithm: Core optimization algorithms (OPRO, GPO, TextGrad)
- config: Centralized configuration system (promptmoo_config)
- data_structures: Immutable data classes (Task, Batch, PredictionResult, etc.)
- task_predictor: Generate predictions using task LLM
- loss_computer: Compute numeric and textual feedback
- gradient_computer: Generate textual gradients from feedback
- prompt_optimizer: Update prompts based on gradients
- observability: Structured logging and output management
"""

# Base algorithm class
from .prompt_algorithm import PromptAlgorithm

# Concrete algorithm classes + their co-located components
from .algorithm import (
    GPO,
    OPRO,
    PE2,
    TextGrad,
    GPOGradientComputer,
    GPOOptimizer,
    OPROGradientComputer,
    OPROOptimizer,
    PE2GradientComputer,
    PE2LossComputer,
    PE2Optimizer,
    TextGradGradientComputer,
    TextGradLossComputer,
    TextGradOptimizer,
)

# Configuration
from .config import PromptMOOConfig, PromptMOODefaults, promptmoo_config, temp_config

# Data structures
from .data_structures import (
    Batch,
    CombinedFeedback,
    DatasetSample,
    NumericFeedback,
    OptimizerResult,
    PredictionResult,
    Task,
    TextGradient,
    TextualFeedback,
    AlgoMetricSeries,
    ExptMetricReport,
    StepMetricResult,
)

# Pipeline base classes and shared implementations
from .task_predictor import StandardTaskPredictor, TaskPredictor
from .loss_computer import (
    LossComputer,
    TaskLevelLossComputer,
)
from .gradient_computer import (
    GradientComputer,
    StandardGradientComputer,
)
from .prompt_optimizer import (
    LLMBasedOptimizer,
    PromptOptimizer,
)

# Supporting modules
from .data_input import Dataset
from .metrics import Accuracy, F1, LCE, Metric, Precision, Recall
from .prompt_template_utils import PromptTemplate
from .task_output_spec import TaskOutputSpec
from .observability import ObservabilityManager
from .prompt_trajectory import PromptTrajectory, TrajectoryElement

__all__ = [
    # Algorithms
    "PromptAlgorithm",
    "OPRO",
    "GPO",
    "TextGrad",
    "PE2",
    # Configuration
    "promptmoo_config",
    "temp_config",
    "PromptMOOConfig",
    "PromptMOODefaults",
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
    "LossComputer",
    "TaskLevelLossComputer",
    "GradientComputer",
    "StandardGradientComputer",
    "PromptOptimizer",
    "LLMBasedOptimizer",
    # Algorithm-specific pipeline components
    "OPROGradientComputer",
    "OPROOptimizer",
    "GPOGradientComputer",
    "GPOOptimizer",
    "TextGradLossComputer",
    "TextGradGradientComputer",
    "TextGradOptimizer",
    "PE2LossComputer",
    "PE2GradientComputer",
    "PE2Optimizer",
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
]

# Resolve deferred forward references now that all types are defined.
# OptimizerResult.new_prompt uses a string annotation "PromptTemplate"
# because prompt_template_utils.py imports from data_structures.py
# (circular at module level). With all modules loaded, rebuild resolves it.
OptimizerResult.model_rebuild(_types_namespace={"PromptTemplate": PromptTemplate})
