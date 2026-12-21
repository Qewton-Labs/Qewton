"""Example tasks with data, made to show what the fingerprint tells apart.

    examples = PoissonExamples()
    recommend(examples.on_mesh().task)                            # FEM, PINN
    recommend(examples.on_mesh(sensors=40).task)                  # PINN, FEM
    recommend(examples.few_modes().task, Measurement())           # PCA-Net
    recommend(examples.moving_sources().task, Measurement())      # FNO

The `.npz` files next to this module are `PoissonExamples().save(...)`.
"""

from qewton.problems.fingerprint.examples.poisson import (
    DirichletPoissonSolver,
    DiskSolution,
    PoissonExample,
    PoissonExamples,
)

__all__ = ["DirichletPoissonSolver", "DiskSolution", "PoissonExample", "PoissonExamples"]
