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

# Core algorithm classes
from .algorithm import GPO, OPRO, PE2, PromptAlgorithm, TextGrad

# Configuration
from .config import PromptMOOConfig, PromptMOODefaults, promptmoo_config, temp_config

# Data structures
from .data_structures import (
    Batch,
    CombinedFeedback,
    DatasetSample,
    NumericFeedback,
    PredictionResult,
    Task,
    TextGradient,
    TextualFeedback,
    AlgoMetricSeries,
    ExptMetricReport,
    StepMetricResult,
)

# Pipeline components
from .task_predictor import StandardTaskPredictor, TaskPredictor
from .loss_computer import (
    GPOLossComputer,
    LossComputer,
    OPROLossComputer,
    PE2LossComputer,
    TaskLevelLossComputer,
    TextGradLossComputer,
)
from .gradient_computer import (
    GradientComputer,
    GPOGradientComputer,
    OPROGradientComputer,
    PE2GradientComputer,
    StandardGradientComputer,
    TextGradGradientComputer,
)
from .prompt_optimizer import (
    GPOOptimizer,
    LLMBasedOptimizer,
    OPROOptimizer,
    PE2Optimizer,
    PromptOptimizer,
    TextGradOptimizer,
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
    # Pipeline components
    "TaskPredictor",
    "StandardTaskPredictor",
    "LossComputer",
    "TaskLevelLossComputer",
    "OPROLossComputer",
    "GPOLossComputer",
    "PE2LossComputer",
    "TextGradLossComputer",
    "GradientComputer",
    "StandardGradientComputer",
    "OPROGradientComputer",
    "GPOGradientComputer",
    "PE2GradientComputer",
    "TextGradGradientComputer",
    "PromptOptimizer",
    "LLMBasedOptimizer",
    "OPROOptimizer",
    "GPOOptimizer",
    "PE2Optimizer",
    "TextGradOptimizer",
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
