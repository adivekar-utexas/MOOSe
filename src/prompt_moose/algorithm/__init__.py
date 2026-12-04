"""Algorithm implementations and their co-located pipeline components.

Each module contains the algorithm-specific Optimizer, GradientComputer,
and LossComputer subclasses co-located with the algorithm class for cohesion.
"""

# Disabled to avoid loading Transformers/PyTorch for unrelated algorithms.
# from .cople import (
#     COPLE,
#     Cople,
#     CopleGradientComputer,
#     CopleInfluentialTokens,
#     CopleOptimizer,
# )
from .emoprompt import (
    EmoPrompt,
    EmoPromptOptimizer,
    EmoPromptSampler,
    EmoPromptSingleRunContext,
    EmoPromptState,
)
from .evo_prompt import EvoPrompt
from .gpo import GPO, GPOSingleRunContext
from .opro import OPRO, OPROSingleRunContext
from .pe2 import PE2
from .textgrad import TextGrad, TextGradSingleRunContext

__all__ = [
    "OPRO",
    "GPO",
    "PE2",
    "TextGrad",
    "EvoPrompt",
    "EmoPrompt",
    "EmoPromptOptimizer",
    "EmoPromptSampler",
    "EmoPromptState",
    # "COPLE",
    # "CopleInfluentialTokens",
    # "CopleOptimizer",
    # "CopleGradientComputer",
    # Single-run contexts
    "GPOSingleRunContext",
    "OPROSingleRunContext",
    "TextGradSingleRunContext",
    "EmoPromptSingleRunContext",
]
