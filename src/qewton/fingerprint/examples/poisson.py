"""Examples of the Poisson equation -Δu = f with u = 0 on the boundary, in 2D.

`PoissonExamples` makes three tasks, each with its data:

on_mesh          f on the vertices of a mesh of the unit disk, u unknown: a forward
                 solve for a PINN or FEM; with `sensors`, observations of u at some
                 vertices make it an inverse problem, where a PINN fits best.
few_modes        a batch of sources made of a few sine modes on a grid of the unit
                 square, and their solutions: both lie in a space of a few
                 dimensions, so PCA-Net fits best.
moving_sources   a batch of narrow Gaussian sources at random centers, and their
                 solutions: they lie on a curved set of dimension 2 that needs many
                 principal components, smooth on an even grid, so FNO fits best.

The batches are solved by `DirichletPoissonSolver`, exactly for the five-point
Laplacian of the grid. On the disk, u is known in closed form (`PoissonExample`
keeps it as the reference solution).

`PoissonExamples().save(directory)` writes the three as `.npz` files (see
`PoissonExample.save`), to be read with `np.load`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np

import qewton.equations as eq
from qewton.backends import NumPyBackend
from qewton.geometries import (
    Circle,
    DiscreteGeometry,
    GridGeometry,
    PointCloud,
    Structure,
)


class DirichletPoissonSolver:
    """Solves -Δu = f with u = 0 on the boundary of the unit square, for the
    five-point Laplacian on a grid of `size` × `size` points with the boundary
    included. The sine transform of the inner points diagonalizes the Laplacian,
    so a batch of sources is solved by four matrix products."""

    def __init__(self, size: int) -> None:
        inner = size - 2
        step = 1.0 / (size - 1)
        k = np.arange(1, inner + 1)
        self.size = size
        self.sines = np.sin(np.pi * np.outer(k, k) / (inner + 1))
        self.scale = (2.0 / (inner + 1)) ** 2
        along = 4.0 / step**2 * np.sin(k * np.pi / (2 * (inner + 1))) ** 2
        self.eigenvalues = along[:, None] + along[None, :]

    def solve(self, sources: np.ndarray) -> np.ndarray:
        """The solutions of the sources of shape (samples, size, size)."""
        sines = self.sines
        spectra = sines @ sources[:, 1:-1, 1:-1] @ sines / self.eigenvalues
        solutions = np.zeros_like(sources)
        solutions[:, 1:-1, 1:-1] = self.scale * (sines @ spectra @ sines)
        return solutions

    def residual(self, solutions: np.ndarray, sources: np.ndarray) -> float:
        """The largest deviation of -Δu from f at the inner points."""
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
    """A task of the Poisson equation and its data: the sources `f` and the
    solutions `u` (the outputs of a batch, or the reference solution of a single
    source), at the points of `geometry`; and, for an inverse problem, the
    `observations` of u at the points `sensors`. The values of f, u and the
    observations end with an axis of size 1, the dimension of the scalar functions:
    (vertices, 1) on a mesh, (samples, size, size, 1) on a grid."""

    task: eq.Task
    geometry: DiscreteGeometry
    f: np.ndarray
    u: np.ndarray
    sensors: np.ndarray | None = None
    observations: np.ndarray | None = None

    @property
    def points(self) -> np.ndarray:
        """The positions of the values of `f` and `u`: one row per vertex of a
        mesh, or (size, size, 2) for a grid, in the order of the values."""
        points = np.asarray(self.geometry.coordinates())
        return points.reshape(*self.geometry.shape, points.shape[-1])

    def save(self, path: str | Path) -> Path:
        """Write the data to the `.npz` file `path`: `points`, `f` and `u`; the
        `cells` of a mesh (vertex indices of each triangle); and `sensors` and
        `observations` if u is observed."""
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
        x1, x2 = points[:, 0], points[:, 1]
        return (1 - x1**2 - x2**2) * np.sin(np.pi * x1) * np.cos(np.pi * x2)

    @staticmethod
    def f(points: np.ndarray) -> np.ndarray:
        x1, x2 = points[:, 0], points[:, 1]
        g = np.sin(np.pi * x1) * np.cos(np.pi * x2)
        g1 = np.pi * np.cos(np.pi * x1) * np.cos(np.pi * x2)
        g2 = -np.pi * np.sin(np.pi * x1) * np.sin(np.pi * x2)
        return 4 * g + 4 * (x1 * g1 + x2 * g2) + 2 * np.pi**2 * (1 - x1**2 - x2**2) * g


class PoissonExamples:
    """The example tasks of -Δu = f with u = 0 on the boundary; `seed` fixes the
    random draws."""

    # The largest distance between neighbouring vertices of the disk's mesh.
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
        self.x = eq.Variable("x", dim=2)
        self.u = eq.FunctionSymbol(eq.Variable("u", dim=1), self.x)
        self.f = eq.FunctionSymbol(eq.Variable("f", dim=1), self.x)

    def save(self, directory: str | Path) -> tuple[Path, ...]:
        """Write the three examples to `directory`: poisson_mesh.npz (with
        `SENSORS` observations), poisson_few_modes.npz and
        poisson_moving_sources.npz."""
        folder = Path(directory)
        folder.mkdir(parents=True, exist_ok=True)
        return (
            self.on_mesh(sensors=self.SENSORS).save(folder / "poisson_mesh"),
            self.few_modes().save(folder / "poisson_few_modes"),
            self.moving_sources().save(folder / "poisson_moving_sources"),
        )

    def problem(self, domain: eq.Domain) -> eq.Problem:
        """-Δu = f on `domain`, u = 0 on its boundary."""
        wall = eq.Boundary(domain)
        return eq.Problem(
            (
                eq.Eq(-eq.lap(self.u, self.x), self.f).on(domain),
                eq.Eq(eq.Restrict(self.u, wall), 0).on(wall),
            )
        )

    def on_mesh(self, sensors: int = 0) -> PoissonExample:
        """f on the vertices of a mesh of the unit disk; u unknown, with noisy
        observations at `sensors` random inner vertices if more than 0."""
        mesh = Circle(self.x, center=[0.0, 0.0], radius=1.0, backend=NumPyBackend)
        geometry = mesh.create_mesh(self.MESH_SPACING).named("Omega")
        domain = eq.domain(geometry)
        points = np.asarray(geometry.coordinates())
        u = DiskSolution.u(points)
        f = _scalar(DiskSolution.f(points))
        problem = self.problem(domain)
        fixed = {self.f: eq.FunctionData(f, on=domain)}
        if sensors <= 0:
            return PoissonExample(
                problem.task(unknown=[self.u], fixed=fixed), geometry, f, _scalar(u)
            )
        where, values = self._observed(points, u, sensors)
        cloud = PointCloud(self.x, where, backend=NumPyBackend, name="sensors")
        observed = eq.FunctionData(values, on=eq.domain(cloud), noisy=True)
        task = problem.task(unknown={self.u: observed}, fixed=fixed)
        return PoissonExample(task, geometry, f, _scalar(u), where, values)

    def _observed(
        self, points: np.ndarray, u: np.ndarray, sensors: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """`sensors` random vertices inside the disk, and noisy values of `u` (one
        per vertex) there, with their value axis."""
        rng = np.random.default_rng(self.seed)
        inner = np.flatnonzero(u != 0)
        chosen = np.sort(rng.choice(inner, min(sensors, len(inner)), replace=False))
        noise = self.SENSOR_NOISE * np.abs(u).max() * rng.normal(size=len(chosen))
        return points[chosen], _scalar(u[chosen] + noise)

    def few_modes(
        self, samples: int | None = None, size: int | None = None
    ) -> PoissonExample:
        """Sources that are random combinations of the sine modes `MODES`, and their
        solutions: a linear family of len(MODES) dimensions."""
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
        their solutions: a curved family of dimension 2."""
        grid, (first, second) = self._grid(size)
        rng = np.random.default_rng(self.seed)
        centers = rng.uniform(*self.CENTERS, size=(samples or self.SAMPLES, 2))
        squared = (first[None] - centers[:, 0, None, None]) ** 2 + (
            second[None] - centers[:, 1, None, None]
        ) ** 2
        return self._batch(grid, np.exp(-squared / (2 * self.WIDTH**2)))

    def _grid(self, size: int | None) -> tuple[GridGeometry, tuple[np.ndarray, ...]]:
        """An even grid of the unit square with `size` points per side, and the
        coordinates of its points."""
        ticks = np.linspace(0.0, 1.0, size or self.GRID)
        coordinates = np.meshgrid(ticks, ticks, indexing="ij")
        grid = GridGeometry(
            self.x, np.stack(coordinates, -1), backend=NumPyBackend, name="Omega"
        )
        return grid, tuple(coordinates)

    def _batch(self, grid: GridGeometry, f: np.ndarray) -> PoissonExample:
        """The task of learning the solutions of the sources `f`, of shape
        (samples, size, size), on `grid`."""
        u = _scalar(DirichletPoissonSolver(f.shape[-1]).solve(f))
        f = _scalar(f)
        domain = eq.domain(grid)
        task = eq.learn(
            inputs={self.f: eq.FunctionData(f, on=domain)},
            outputs={self.u: eq.FunctionData(u, on=domain)},
            problem=self.problem(domain),
        )
        return PoissonExample(task, grid, f, u)


def _scalar(values: np.ndarray) -> np.ndarray:
    """The values of a scalar function with its value axis, of size 1, at the end."""
    return values[..., np.newaxis]
