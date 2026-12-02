"""Test matrix of choosing the backend in one place: object × choice.

Everything Qewton creates without a backend takes the backend in use: the
one of the innermost `use_backend` context, else of `set_backend`. A
traced function (`FromFunctionNode`) uses its own backend for the nodes
created while tracing. Objects with a natural source of their backend take
it from there (a sampler from its geometry). The backend that differs from
the default is a subclass of `TorchBackend`, defined here (tests take
their backends from `backend_registry`, so no other test runs over it).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Callable

import pytest

from qewton.algorithms.building_blocks.math import Sin
from qewton.algorithms.building_blocks.parameters import ParameterNode
from qewton.algorithms.dl_models.fcn import FCN
from qewton.backends import backend_in_use, set_backend, use_backend
from qewton.backends.torch.base import TorchBackend
from qewton.config.variables import Variable
from qewton.data.dataloaders.sampler.random_sampler import RandomUniformSampler
from qewton.geometries.continuous.domains_1d.interval import Interval
from qewton.graphs.control_nodes.graph_node import FromFunctionNode
from qewton.optim import Adam
from qewton.optim.trainer.optimizers.schedulers import StepLR


@pytest.fixture(scope="module")
def other():
    """A second deep learning backend, computing like torch."""
    return type("OtherBackend", (TorchBackend,), {"__module__": __name__})

X = Variable("x", 1)


def _nodes(node) -> list:
    """`node` and every node inside it."""
    found = [node]
    inner = getattr(node, "inner_graph", None)
    for child in inner.sorted_nodes if inner is not None else []:
        found.extend(_nodes(child))
    return found


#: What is created; each returns the objects whose backend is checked.
CREATED: dict[str, Callable[[], list]] = {
    "model": lambda: _nodes(FCN(in_neurons=1, hidden_neurons=4, out_neurons=1, n_hidden_layers=1)),
    "traced_function": lambda: _nodes(FromFunctionNode(lambda x: Sin()(x) * 2.0)),
    "parameter": lambda: [ParameterNode((2,))],
    "geometry_and_sampler": lambda: (lambda g: [g, RandomUniformSampler(g, n_points=4)])(Interval(X, 0.0, 1.0)),
    "optimizer": lambda: [Adam()],
    "scheduler": lambda: [StepLR(step_size=2, gamma=0.5)],
}


@contextmanager
def _set_backend(backend) -> Iterator[None]:
    """`set_backend` for the duration of a test."""
    previous = backend_in_use()
    set_backend(backend)
    try:
        yield
    finally:
        set_backend(previous)


#: How the backend is chosen.
CHOICES: dict[str, Callable] = {"use_backend": use_backend, "set_backend": _set_backend}


@pytest.mark.parametrize("choice", list(CHOICES))
@pytest.mark.parametrize("created", list(CREATED))
def test_created_objects_take_the_chosen_backend(created, choice, other):
    with CHOICES[choice](other):
        objects = CREATED[created]()
    assert {type(o).__name__: o.backend for o in objects if o.backend is not other} == {}


def test_a_traced_function_creates_its_nodes_with_its_backend(other):
    node = FromFunctionNode(lambda x: Sin()(x) * 2.0, backend=other)
    assert all(n.backend is other for n in _nodes(node))


def test_contexts_nest_and_end(other):
    outer = backend_in_use()
    with use_backend(other):
        with use_backend(TorchBackend):
            assert backend_in_use() is TorchBackend
        assert backend_in_use() is other
    assert backend_in_use() is outer


def test_a_given_backend_wins_over_the_backend_in_use(other):
    with use_backend(other):
        assert ParameterNode((2,), backend=TorchBackend).backend is TorchBackend


def test_a_sampler_takes_the_backend_of_its_geometry(other):
    geometry = Interval(X, 0.0, 1.0, backend=other)
    assert RandomUniformSampler(geometry, n_points=4).backend is other
    with pytest.raises(ValueError, match="backend of its geometry"):
        RandomUniformSampler(geometry, n_points=4, backend=TorchBackend)
