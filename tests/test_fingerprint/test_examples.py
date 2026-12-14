"""The Poisson examples: exact data, and the approaches they are made for."""

import numpy as np
import pytest

import qewton.equations as eq
from qewton.equations.analysis import AnalysisContext, TrainingMode
from qewton.equations.model import TaskKind
from qewton.fingerprint import (
    DataAnalysis,
    Fit,
    FNOApproach,
    ManifoldFeature,
    PCANetApproach,
    PinnWithFcn,
    PodFeature,
    recommend,
)
from qewton.fingerprint.examples import DirichletPoissonSolver, PoissonExamples
from qewton.fingerprint.examples.poisson import DiskSolution

EXAMPLES = PoissonExamples()
SAMPLES, SIZE = 200, 32


def ranked(task):
    found = recommend(task, analysis=DataAnalysis())
    return [a.approach for a in found.assessments], found


class TestSolver:
    def test_solutions_satisfy_the_discrete_equation(self):
        sources = np.random.default_rng(0).normal(size=(3, 17, 17))
        solver = DirichletPoissonSolver(17)
        solutions = solver.solve(sources)
        assert solver.residual(solutions, sources) < 1e-9
        assert np.all(solutions[:, [0, -1], :] == 0) and np.all(
            solutions[:, :, [0, -1]] == 0
        )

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
    def test_a_forward_solve_for_physics_informed_approaches(self):
        example = EXAMPLES.on_mesh()
        assert example.task.kind is TaskKind.FORWARD
        vertices = len(example.geometry.coordinates())
        assert example.f.shape == example.u.shape == (vertices, 1)
        found = recommend(example.task)
        assert found.of(PinnWithFcn).fit is Fit.SUITABLE

    def test_sensors_make_an_inverse_problem_where_a_pinn_ranks_first(self):
        example = EXAMPLES.on_mesh(sensors=40)
        assert example.task.kind is TaskKind.INVERSE
        modes = AnalysisContext(example.task).training_modes
        assert modes[EXAMPLES.u] is TrainingMode.HYBRID
        assert recommend(example.task).assessments[0].approach is PinnWithFcn


class TestBatches:
    @pytest.mark.parametrize("make", ["few_modes", "moving_sources"])
    def test_the_outputs_solve_the_inputs(self, make):
        example = getattr(EXAMPLES, make)(samples=10, size=SIZE)
        assert example.f.shape == example.u.shape == (10, SIZE, SIZE, 1)
        solver = DirichletPoissonSolver(SIZE)
        assert solver.residual(example.u[..., 0], example.f[..., 0]) < 1e-8

    @pytest.mark.parametrize("make", ["few_modes", "moving_sources"])
    def test_samples_per_instance_rank_as_a_learned_mapping(self, make):
        learned = getattr(EXAMPLES, make)(samples=SAMPLES, size=SIZE)
        domain = eq.domain(learned.geometry)
        task = EXAMPLES.problem(domain).task(
            unknown={EXAMPLES.u: eq.FunctionData(learned.u, on=domain)},
            varying={EXAMPLES.f: eq.FunctionData(learned.f, on=domain)},
        )
        assert task.kind is TaskKind.LEARNED_MAPPING
        order, found = ranked(task)
        assert order == ranked(learned.task)[0]
        assert all(a.fit is Fit.SUITABLE for a in found.assessments)
        assert order.index(PinnWithFcn) > order.index(FNOApproach)

    def test_few_modes_suit_pca_net(self):
        order, found = ranked(EXAMPLES.few_modes(samples=SAMPLES, size=SIZE).task)
        assert order.index(PCANetApproach) < order.index(FNOApproach)
        assert found.fingerprint[PodFeature.OUTPUTS_MODES] == len(PoissonExamples.MODES)
        assert found.fingerprint[ManifoldFeature.OUTPUTS_CURVED] is False

    def test_few_modes_suggest_a_small_linear_pca_net(self):
        _, found = ranked(EXAMPLES.few_modes(samples=SAMPLES, size=SIZE).task)
        settings = {s.name: s.value for s in found.of(PCANetApproach).settings}
        modes = len(PoissonExamples.MODES)
        assert settings["pca_n_input"] == modes
        assert settings["pca_n_output"] == 2 * modes
        assert settings["fcn_hidden_layers"] == 1

    def test_moving_sources_suit_fno(self):
        order, found = ranked(EXAMPLES.moving_sources(samples=SAMPLES, size=SIZE).task)
        assert order.index(FNOApproach) < order.index(PCANetApproach)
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
