"""Algorithm implementations and their co-located pipeline components.

Each module contains the algorithm-specific Optimizer, GradientComputer,
and LossComputer subclasses co-located with the algorithm class for cohesion.
"""

from .cople import (
    COPLE,
    Cople,
    CopleGradientComputer,
    CopleInfluentialTokens,
    CopleOptimizer,
)
from .emoprompt import EmoPrompt, EmoPromptOptimizer, EmoPromptSampler, EmoPromptState
from .gpo import GPO
from .opro import OPRO
from .pe2 import PE2
from .textgrad import TextGrad
from .evo_prompt import EvoPrompt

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
    "COPLE",
    "CopleInfluentialTokens",
    "CopleOptimizer",
    "CopleGradientComputer",
]
