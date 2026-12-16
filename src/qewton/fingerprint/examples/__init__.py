"""Example tasks with data, made to show what the fingerprint tells apart.

from qewton.fingerprint.examples import PoissonExamples
from qewton.fingerprint import DataAnalysis, recommend

examples = PoissonExamples()
print(recommend(examples.on_mesh().task))                                  # PINN, FEM
print(recommend(examples.few_modes().task, analysis=DataAnalysis()))       # PCA-Net
print(recommend(examples.moving_sources().task, analysis=DataAnalysis()))  # FNO
"""

from qewton.fingerprint.examples.poisson import (
    DirichletPoissonSolver,
    PoissonExample,
    PoissonExamples,
)

__all__ = ["DirichletPoissonSolver", "PoissonExample", "PoissonExamples"]
