"""Algorithm implementations: OPRO, GPO, TextGrad, PE2.

Each module also contains the algorithm-specific Optimizer, GradientComputer,
LossComputer, and TrajectoryElement subclasses that were co-located with the
algorithm class for cohesion.
"""

from .gpo import (
    GPO,
    GPOGradientComputer,
    GPOLossComputer,
    GPOOptimizer,
    GPOTrajectoryElement,
)
from .opro import (
    OPRO,
    OPROGradientComputer,
    OPROLossComputer,
    OPROOptimizer,
    OPROTrajectoryElement,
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
    "OPROLossComputer",
    "OPROTrajectoryElement",
    # GPO components
    "GPOOptimizer",
    "GPOGradientComputer",
    "GPOLossComputer",
    "GPOTrajectoryElement",
    # TextGrad components
    "TextGradOptimizer",
    "TextGradGradientComputer",
    "TextGradLossComputer",
    # PE2 components
    "PE2Optimizer",
    "PE2GradientComputer",
    "PE2LossComputer",
]
