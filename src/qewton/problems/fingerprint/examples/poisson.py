"""Examples of the Poisson equation -Δu = f with u = 0 on the boundary, in 2D.

`PoissonExamples` makes three tasks, each with its data:

- `on_mesh`: f on the vertices of a mesh of the unit disk, u unknown: a forward
  solve; with sensors, also noisy observations of u at some vertices, which a
  classical solve leaves unused.
- `few_modes`: a batch of sources made of a few sine modes on a grid of the unit
  square, and their solutions: both lie in a space of a few dimensions.
- `moving_sources`: a batch of narrow Gaussian sources at random centers, and
  their solutions: they lie on a curved set of dimension 2 that needs many
  principal components, smooth on an even grid.

The batches are solved by `DirichletPoissonSolver`, exactly for the five-point
Laplacian of the grid. On the disk, u is known in closed form (`DiskSolution`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np

from qewton.backends import NumPyBackend
from qewton.config.axes import BatchAxes
from qewton.config.variables import Variable
from qewton.geometries import (
    Circle,
    DiscreteGeometry,
    GridGeometry,
    PointCloud,
    Structure,
)
from qewton.problems.equations import (
    ArrayData,
    Boundary,
    Eq,
    FunctionSymbol,
    Problem,
    SetNode,
    Task,
    domain,
    lap,
)


class DirichletPoissonSolver:
    """Solves -Δu = f with u = 0 on the boundary of the unit square, for the
    five-point Laplacian on a grid with the boundary included. The sine transform
    of the inner points diagonalizes the Laplacian, so a batch of sources is solved
    by four matrix products.

    Args:
        size: The points per side of the grid.

    Attributes:
        size (int): The points per side of the grid.
    """

    def __init__(self, size: int) -> None:
        inner = size - 2
        step = 1.0 / (size - 1)
        k = np.arange(1, inner + 1)
        self.size = size
        self._sines = np.sin(np.pi * np.outer(k, k) / (inner + 1))
        self._scale = (2.0 / (inner + 1)) ** 2
        along = 4.0 / step**2 * np.sin(k * np.pi / (2 * (inner + 1))) ** 2
        self._eigenvalues = along[:, None] + along[None, :]

    def solve(self, sources: np.ndarray) -> np.ndarray:
        """Solve for a batch of sources.

        Args:
            sources: The sources, of shape (samples, size, size).

        Returns:
            The solutions, of the same shape.
        """
        sines = self._sines
        spectra = sines @ sources[:, 1:-1, 1:-1] @ sines / self._eigenvalues
        solutions = np.zeros_like(sources)
        solutions[:, 1:-1, 1:-1] = self._scale * (sines @ spectra @ sines)
        return solutions

    def residual(self, solutions: np.ndarray, sources: np.ndarray) -> float:
        """How far solutions are from solving the discrete equation.

        Args:
            solutions: The solutions, of shape (samples, size, size).
            sources: Their sources, of the same shape.

        Returns:
            The largest deviation of -Δu from f at the inner points.
        """
        step = 1.0 / (self.size - 1)
        u = solutions
        laplacian = (
            u[:, 2:, 1:-1]
            + u[:, :-2, 1:-1]
            + u[:, 1:-1, 2:]
            + u[:, 1:-1, :-2]
            - 4 * u[:, 1:-1, 1:-1]
        ) / step**2
        return float(np.abs(-laplacian - sources[:, 1:-1, 1:-1]).max())


@dataclass(frozen=True, eq=False)
class PoissonExample:
    """A task of the Poisson equation and its data. The values of f, u and the
    observations end with an axis of size 1, the dimension of the scalar
    functions: (vertices, 1) on a mesh, (samples, size, size, 1) on a grid.

    Args:
        task: The task.
        geometry: Where f and u sit.
        f: The sources.
        u: The solutions: the outputs of a batch, or the reference solution of a
            single source.
        sensors: The points of the observations of u, if observed.
        observations: The observations of u there.

    Attributes:
        task (Task): The task.
        geometry (DiscreteGeometry): Where f and u sit.
        f (np.ndarray): The sources.
        u (np.ndarray): The solutions.
        sensors (np.ndarray or None): The points of the observations.
        observations (np.ndarray or None): The observations.
        points (np.ndarray): The positions of the values of f and u: one row per
            vertex of a mesh, or (size, size, 2) for a grid.
    """

    task: Task
    geometry: DiscreteGeometry
    f: np.ndarray
    u: np.ndarray
    sensors: np.ndarray | None = None
    observations: np.ndarray | None = None

    @property
    def points(self) -> np.ndarray:
        points = np.asarray(self.geometry.coordinates())
        return points.reshape(*self.geometry.shape, points.shape[-1])

    def save(self, path: str | Path) -> Path:
        """Write the data to an `.npz` file, to be read with `np.load`: `points`,
        `f` and `u`; the `cells` of a mesh (vertex indices of each triangle); and
        `sensors` and `observations` if u is observed.

        Args:
            path: The file; its suffix becomes `.npz`.

        Returns:
            The file written.
        """
        arrays = {"points": self.points, "f": self.f, "u": self.u}
        if self.geometry.structure is Structure.MESH:
            arrays["cells"] = np.asarray(self.geometry.cells)
        if self.sensors is not None and self.observations is not None:
            arrays["sensors"] = self.sensors
            arrays["observations"] = self.observations
        target = Path(path).with_suffix(".npz")
        np.savez_compressed(target, **arrays)
        return target


class DiskSolution:
    """u = (1 - |x|²) sin(πx₁) cos(πx₂) on the unit disk, which vanishes on its
    boundary, and its source f = -Δu = 4g + 4 x·∇g + 2π²(1 - |x|²) g for
    g = sin(πx₁) cos(πx₂)."""

    @staticmethod
    def u(points: np.ndarray) -> np.ndarray:
        """The solution.

        Args:
            points: The points, of shape (points, 2).

        Returns:
            The values of u there.
        """
        x1, x2 = points[:, 0], points[:, 1]
        return (1 - x1**2 - x2**2) * np.sin(np.pi * x1) * np.cos(np.pi * x2)

    @staticmethod
    def f(points: np.ndarray) -> np.ndarray:
        """The source.

        Args:
            points: The points, of shape (points, 2).

        Returns:
            The values of f there.
        """
        x1, x2 = points[:, 0], points[:, 1]
        g = np.sin(np.pi * x1) * np.cos(np.pi * x2)
        g1 = np.pi * np.cos(np.pi * x1) * np.cos(np.pi * x2)
        g2 = -np.pi * np.sin(np.pi * x1) * np.sin(np.pi * x2)
        return 4 * g + 4 * (x1 * g1 + x2 * g2) + 2 * np.pi**2 * (1 - x1**2 - x2**2) * g


class PoissonExamples:
    """The example tasks of -Δu = f with u = 0 on the boundary.

    Args:
        seed: Fixes the random draws.

    Attributes:
        seed (int): Fixes the random draws.
        x (Variable): The coordinate.
        u (FunctionSymbol): The unknown.
        f (FunctionSymbol): The source.
    """

    # The largest distance between neighbouring vertices of the mesh of the disk.
    MESH_SPACING: ClassVar[float] = 0.05
    # The vertices with observations in the saved mesh example, and their noise
    # relative to the largest value of u.
    SENSORS: ClassVar[int] = 40
    SENSOR_NOISE: ClassVar[float] = 0.01
    # The grid points per side of the unit square, and the samples of a batch.
    GRID: ClassVar[int] = 64
    SAMPLES: ClassVar[int] = 1000
    # The sine modes (k, l) of the sources of `few_modes`.
    MODES: ClassVar[tuple[tuple[int, int], ...]] = ((1, 1), (1, 2), (2, 1), (2, 2))
    # The width of the sources of `moving_sources`, and the range of their centers.
    WIDTH: ClassVar[float] = 0.06
    CENTERS: ClassVar[tuple[float, float]] = (0.2, 0.8)

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self.x = Variable("x", dim=2)
        self.u = FunctionSymbol(Variable("u", dim=1), self.x)
        self.f = FunctionSymbol(Variable("f", dim=1), self.x)

    def save(self, directory: str | Path) -> tuple[Path, ...]:
        """Write the three examples: poisson_mesh.npz (with `SENSORS`
        observations), poisson_few_modes.npz and poisson_moving_sources.npz.

        Args:
            directory: The folder; made if missing.

        Returns:
            The files written.
        """
        folder = Path(directory)
        folder.mkdir(parents=True, exist_ok=True)
        return (
            self.on_mesh(sensors=self.SENSORS).save(folder / "poisson_mesh"),
            self.few_modes().save(folder / "poisson_few_modes"),
            self.moving_sources().save(folder / "poisson_moving_sources"),
        )

    def problem(self, on: SetNode) -> Problem:
        """The equations.

        Args:
            on: The domain.

        Returns:
            -Δu = f on the domain, u = 0 on its boundary.
        """
        return Problem(
            [
                Eq(-lap(self.u, self.x), self.f, on=on),
                Eq(self.u, 0, on=Boundary(on)),
            ]
        )

    def on_mesh(self, sensors: int = 0) -> PoissonExample:
        """f on the vertices of a mesh of the unit disk, u unknown.

        Args:
            sensors: The number of random inner vertices with noisy observations
                of u; none if 0.

        Returns:
            A forward solve, with observations if there are sensors.
        """
        disk = Circle(self.x, center=[0.0, 0.0], radius=1.0, backend=NumPyBackend)
        geometry = disk.create_mesh(self.MESH_SPACING).named("Omega")
        on = domain(geometry)
        points = np.asarray(geometry.coordinates())
        u = DiskSolution.u(points)
        f = _scalar(DiskSolution.f(points))
        problem = self.problem(on)
        given = {self.f: ArrayData(f, on=on)}
        if sensors <= 0:
            task = problem.task(unknowns=[self.u], given=given)
            return PoissonExample(task, geometry, f, _scalar(u))
        where, values = self._observed(points, u, sensors)
        cloud = PointCloud(self.x, where, backend=NumPyBackend, name="sensors")
        observed = {self.u: ArrayData(values, on=domain(cloud), noisy=True)}
        task = problem.task(unknowns=[self.u], given=given, observed=observed)
        return PoissonExample(task, geometry, f, _scalar(u), where, values)

    def _observed(
        self, points: np.ndarray, u: np.ndarray, sensors: int
    ) -> tuple[np.ndarray, np.ndarray]:
        # Random vertices inside the disk, and noisy values of u there.
        rng = np.random.default_rng(self.seed)
        inner = np.flatnonzero(u != 0)
        chosen = np.sort(rng.choice(inner, min(sensors, len(inner)), replace=False))
        noise = self.SENSOR_NOISE * np.abs(u).max() * rng.normal(size=len(chosen))
        return points[chosen], _scalar(u[chosen] + noise)

    def few_modes(
        self, samples: int | None = None, size: int | None = None
    ) -> PoissonExample:
        """Sources that are random combinations of the sine modes `MODES`, and their
        solutions: a linear family of len(MODES) dimensions.

        Args:
            samples: The samples; `SAMPLES` if None.
            size: The grid points per side; `GRID` if None.

        Returns:
            The batch.
        """
        grid, (first, second) = self._grid(size)
        rng = np.random.default_rng(self.seed)
        weights = rng.normal(size=(samples or self.SAMPLES, len(self.MODES)))
        shapes = np.stack(
            [
                np.sin(k * np.pi * first) * np.sin(l * np.pi * second)
                for k, l in self.MODES
            ]
        )
        return self._batch(grid, np.einsum("sm,mij->sij", weights, shapes))

    def moving_sources(
        self, samples: int | None = None, size: int | None = None
    ) -> PoissonExample:
        """Gaussian sources of width `WIDTH` at random centers in `CENTERS`², and
        their solutions: a curved family of dimension 2.

        Args:
            samples: The samples; `SAMPLES` if None.
            size: The grid points per side; `GRID` if None.

        Returns:
            The batch.
        """
        grid, (first, second) = self._grid(size)
        rng = np.random.default_rng(self.seed)
        centers = rng.uniform(*self.CENTERS, size=(samples or self.SAMPLES, 2))
        squared = (first[None] - centers[:, 0, None, None]) ** 2 + (
            second[None] - centers[:, 1, None, None]
        ) ** 2
        return self._batch(grid, np.exp(-squared / (2 * self.WIDTH**2)))

    def _grid(self, size: int | None) -> tuple[GridGeometry, tuple[np.ndarray, ...]]:
        # An even grid of the unit square, and the coordinates of its points.
        ticks = np.linspace(0.0, 1.0, size or self.GRID)
        coordinates = np.meshgrid(ticks, ticks, indexing="ij")
        grid = GridGeometry(
            self.x, np.stack(coordinates, -1), backend=NumPyBackend, name="Omega"
        )
        return grid, tuple(coordinates)

    def _batch(self, grid: GridGeometry, f: np.ndarray) -> PoissonExample:
        # The sources of shape (samples, size, size) given per instance, and their
        # solutions observed per instance.
        u = _scalar(DirichletPoissonSolver(f.shape[-1]).solve(f))
        f = _scalar(f)
        on = domain(grid)
        batch = BatchAxes(None)
        task = self.problem(on).task(
            unknowns=[self.u],
            given={self.f: ArrayData(f, on=on, batch=batch)},
            observed={self.u: ArrayData(u, on=on, batch=batch)},
        )
        return PoissonExample(task, grid, f, u)


def _scalar(values: np.ndarray) -> np.ndarray:
    # The values of a scalar function with its value axis of size 1 at the end.
    return values[..., np.newaxis]
