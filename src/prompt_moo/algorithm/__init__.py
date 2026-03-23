"""Algorithm implementations: OPRO, GPO, TextGrad, PE2.

Each module contains the algorithm-specific Optimizer, GradientComputer,
and LossComputer subclasses co-located with the algorithm class for cohesion.
"""

from .gpo import (
    GPO,
    GPOGradientComputer,
    GPOOptimizer,
)
from .opro import (
    OPRO,
    OPROGradientComputer,
    OPROOptimizer,
)
from .pe2 import (
    PE2,
    PE2GradientComputer,
    PE2LossComputer,
    PE2Optimizer,
)
from .textgrad import (
    TextGrad,
    TextGradGradientComputer,
    TextGradLossComputer,
    TextGradOptimizer,
)

__all__ = [
    # Algorithms
    "OPRO",
    "GPO",
    "TextGrad",
    "PE2",
    # OPRO components
    "OPROOptimizer",
    "OPROGradientComputer",
    # GPO components
    "GPOOptimizer",
    "GPOGradientComputer",
    # TextGrad components
    "TextGradOptimizer",
    "TextGradGradientComputer",
    "TextGradLossComputer",
    # PE2 components
    "PE2Optimizer",
    "PE2GradientComputer",
    "PE2LossComputer",
]
