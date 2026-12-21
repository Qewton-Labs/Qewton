"""The Poisson examples: exact data, and the approaches they are made for."""

# pylint: disable=missing-function-docstring
import numpy as np
import pytest

from qewton.problems.equations import BatchKind, Direction
from qewton.problems.fingerprint import (
    FiniteElements,
    Fit,
    FNOApproach,
    ManifoldFeature,
    Measurement,
    PCANetApproach,
    PinnWithFcn,
    PodFeature,
    TaskFeature,
    recommend,
)
from qewton.problems.fingerprint.examples import (
    DirichletPoissonSolver,
    DiskSolution,
    PoissonExamples,
)

EXAMPLES = PoissonExamples()
SAMPLES, SIZE = 200, 32


def ranked(task):
    found = recommend(task, Measurement())
    return [a.approach for a in found.assessments], found


class TestSolutions:
    def test_the_solver_satisfies_the_discrete_equation(self):
        sources = np.random.default_rng(0).normal(size=(3, 17, 17))
        solver = DirichletPoissonSolver(17)
        solutions = solver.solve(sources)
        assert solver.residual(solutions, sources) < 1e-9
        assert np.all(solutions[:, [0, -1], :] == 0)
        assert np.all(solutions[:, :, [0, -1]] == 0)

    def test_the_disk_solution_vanishes_on_the_circle_and_fits_its_source(self):
        angles = np.linspace(0.0, 2 * np.pi, 9)
        circle = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        assert np.allclose(DiskSolution.u(circle), 0.0)
        step = 1e-4
        points = np.random.default_rng(1).uniform(-0.6, 0.6, size=(5, 2))
        laplacian = sum(
            DiskSolution.u(points + step * e) + DiskSolution.u(points - step * e)
            for e in np.eye(2)
        )
        laplacian = (laplacian - 4 * DiskSolution.u(points)) / step**2
        assert np.allclose(-laplacian, DiskSolution.f(points), atol=1e-4)


class TestOnMesh:
    def test_a_forward_solve_ranks_finite_elements_first(self):
        example = EXAMPLES.on_mesh()
        vertices = len(example.geometry.coordinates())
        assert example.f.shape == example.u.shape == (vertices, 1)
        found = recommend(example.task)
        assert found.fingerprint[TaskFeature.DIRECTION] == Direction.FORWARD.value
        assert [a.approach for a in found.best] == [FiniteElements, PinnWithFcn]

    def test_observations_rank_a_pinn_first(self):
        found = recommend(EXAMPLES.on_mesh(sensors=40).task)
        assert found.fingerprint[TaskFeature.OBSERVED] == 1
        assert found.fingerprint[TaskFeature.NOISY] is True
        assert found.best[0].approach is PinnWithFcn


class TestBatches:
    @pytest.mark.parametrize("make", ["few_modes", "moving_sources"])
    def test_the_outputs_solve_the_inputs(self, make):
        example = getattr(EXAMPLES, make)(samples=10, size=SIZE)
        assert example.f.shape == example.u.shape == (10, SIZE, SIZE, 1)
        solver = DirichletPoissonSolver(SIZE)
        assert solver.residual(example.u[..., 0], example.f[..., 0]) < 1e-8

    @pytest.mark.parametrize("make", ["few_modes", "moving_sources"])
    def test_a_batch_suits_every_approach_of_operator_learning(self, make):
        _, found = ranked(getattr(EXAMPLES, make)(samples=SAMPLES, size=SIZE).task)
        fingerprint = found.fingerprint
        assert fingerprint[TaskFeature.BATCH_KIND] == BatchKind.OPERATOR_LEARNING.value
        assert all(a.fit is Fit.SUITABLE for a in found.assessments)

    def test_few_modes_suit_pca_net(self):
        order, found = ranked(EXAMPLES.few_modes(samples=SAMPLES, size=SIZE).task)
        assert order[0] is PCANetApproach
        assert found.fingerprint[PodFeature.OUTPUTS_MODES] == len(PoissonExamples.MODES)
        assert found.fingerprint[ManifoldFeature.OUTPUTS_CURVED] is False

    def test_moving_sources_suit_fno(self):
        order, found = ranked(EXAMPLES.moving_sources(samples=SAMPLES, size=SIZE).task)
        assert order[0] is FNOApproach and order[-1] is PCANetApproach
        assert found.fingerprint[ManifoldFeature.OUTPUTS_CURVED] is True


class TestSave:
    def test_the_mesh_example_round_trips(self, tmp_path):
        example = EXAMPLES.on_mesh(sensors=10)
        saved = np.load(example.save(tmp_path / "mesh"))
        assert set(saved.files) == {
            "points",
            "f",
            "u",
            "cells",
            "sensors",
            "observations",
        }
        assert np.array_equal(saved["u"], example.u)
        assert saved["sensors"].shape == (10, 2)
        assert saved["observations"].shape == (10, 1)

    def test_a_batch_keeps_its_grid_next_to_the_values(self, tmp_path):
        example = EXAMPLES.few_modes(samples=3, size=8)
        saved = np.load(example.save(tmp_path / "batch"))
        assert set(saved.files) == {"points", "f", "u"}
        assert saved["points"].shape == (8, 8, 2)
        assert saved["f"].shape == saved["u"].shape == (3, 8, 8, 1)
        assert np.allclose(saved["points"][2, 5], [2 / 7, 5 / 7])
