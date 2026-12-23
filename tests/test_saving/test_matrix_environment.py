"""Test matrix of what saving leaves out: object × check.

Saved is what an object is and what a training has reached; not saved is
where and how a run computes and what a run leaves behind, declared
`Transient` (config DECISIONS). Every case is an object after it has run
or moved, with its transient attributes set. It is saved and loaded: the
loaded object has none of them set (they were not in the file), and reads
their defaults.
"""

import inspect
import os
import pickle
import subprocess
import sys
import textwrap
from typing import Callable

import pytest
import torch

from qewton.algorithms.building_blocks.conv import FunctionalBatchNorm
from qewton.algorithms.building_blocks.parameters import ParameterNode
from qewton.algorithms.building_blocks import ReLU
from qewton.graphs.node_set import NodeSet
from qewton.algorithms.dl_models.fcn import FCN
from qewton.config.axes import AxesDim, BatchAxes, FeatureAxes
from qewton.config.data_configurations import DataConfiguration
from qewton.config.devices import cpu
from qewton.config.saving.callables import load, save
from qewton.config.saving.saving import Transient
from qewton.config.variables import Variable
from qewton.data.dataloaders.data_loader import DataLoader
from qewton.data.dataloaders.sampler.random_sampler import RandomUniformSampler
from qewton.data.datasets.array_data.base import ArrayLikeDataSet
from qewton.geometries import Rectangle
from qewton.optim.base import EvaluationPhase

X = Variable("x", 2)


def _sampler_after_a_run():
    sampler = RandomUniformSampler(Rectangle(X, [0.0, 0.0], 1.0, 1.0), n_points=8)
    sampler.cache(2)
    sampler.forward()
    sampler.set_mesh_mode(max_vertex_distance=0.5)
    sampler.forward()
    return sampler


def _loader_after_a_run():
    data = torch.arange(20.0).reshape(10, 2)
    config = DataConfiguration(BatchAxes(AxesDim(10)), FeatureAxes(X))
    loader = DataLoader(ArrayLikeDataSet(data, config), batch_size=4, splitting_ratio=(1.0, 0.0, 0.0))
    loader.to(cpu)
    loader.set_mode(EvaluationPhase.TRAIN)
    loader.set_step(0)
    loader.forward()  # starts the next batch ahead
    return loader


def _geometry_moved():
    geometry = Rectangle(X, [0.0, 0.0], 1.0, 1.0)
    geometry.to(cpu)
    return geometry


def _model_moved_and_run():
    model = FCN(in_neurons=X, hidden_neurons=4, out_neurons=1, n_hidden_layers=1)
    model.to(cpu)
    model.set_mode(EvaluationPhase.TRAIN)
    model.set_step(3)
    model(torch.ones(5, 2))
    return model


def _parameters_moved():
    node = ParameterNode(torch.ones(3))
    node.to(cpu)
    return node


def _batch_norm_in_training():
    norm = FunctionalBatchNorm(dim=2, momentum=0.1)
    norm.set_mode(EvaluationPhase.TRAIN)
    return norm


#: name: the object after it has run or moved.
def _node_set_iterated():
    nodes = NodeSet([ReLU(), ReLU()])
    list(nodes)  # orders them
    return nodes


OBJECTS: dict[str, Callable] = {
    "sampler": _sampler_after_a_run,
    "data-loader": _loader_after_a_run,
    "geometry": _geometry_moved,
    "model": _model_moved_and_run,
    "parameters": _parameters_moved,
    "batch-norm": _batch_norm_in_training,
    "node-set": _node_set_iterated,
}


def _transient_names(obj) -> list[str]:
    return [
        name
        for cls in type(obj).__mro__
        for name, value in vars(cls).items()
        if isinstance(value, Transient)
    ]


def check_was_not_saved(obj, loaded):
    set_before = [name for name in _transient_names(obj) if name in obj.__dict__]
    assert set_before, "the case sets none of its transient attributes"
    assert not [name for name in _transient_names(loaded) if name in loaded.__dict__]


def check_reads_its_defaults(obj, loaded):
    fresh = type(obj).__new__(type(obj))
    for name in _transient_names(loaded):
        expected, value = getattr(fresh, name), getattr(loaded, name)
        assert type(value) is type(expected), name
        # a default without its own equality (e.g. LoaderDeviceState) equals by its attributes
        assert value is expected or value == expected or vars(value) == vars(expected), name


CHECKS = {
    "was-not-saved": check_was_not_saved,
    "reads-its-defaults": check_reads_its_defaults,
}


#: (name, check): why it does not hold yet.
GAPS: dict[tuple[str, str | None], str] = {}


def _cases():
    for name in OBJECTS:
        for check in CHECKS:
            reason = GAPS.get((name, check)) or GAPS.get((name, None))
            marks = [pytest.mark.xfail(strict=True, reason=reason)] if reason else []
            yield pytest.param(name, check, marks=marks, id=f"{name}-{check}")


@pytest.mark.parametrize("name, check", _cases())
def test_environment_is_not_saved(name, check, tmp_path):
    obj = OBJECTS[name]()
    save(obj, tmp_path / name, replace=True)
    CHECKS[check](obj, load(tmp_path / name))


def test_a_copied_data_loader_starts_without_its_device_state():
    loader = _loader_after_a_run()
    assert loader._on_device.next_batches
    copied = pickle.loads(pickle.dumps(loader))
    assert not copied._on_device.next_batches and not copied._on_device.positions
    assert copied._progress == loader._progress


def test_every_transient_declaration_has_a_case():
    """Classes declaring `Transient` attributes, by module: each has a case
    above (itself or a subclass)."""
    import qewton  # noqa: F401  (imports the classes)

    declaring = {
        cls
        for module in list(sys.modules.values())
        if getattr(module, "__name__", "").startswith("qewton.")
        for _, cls in inspect.getmembers(module, inspect.isclass)
        if cls.__module__ == module.__name__
        and any(isinstance(value, Transient) for value in vars(cls).values())
    }
    covered = {type(build()) for build in OBJECTS.values()}
    from qewton.graphs.graphs import Graph  # a graph's run state: test_save_graph

    missing = [
        cls.__qualname__
        for cls in declaring
        if cls is not Graph and not any(issubclass(case, cls) for case in covered)
    ]
    assert not missing


def _gpus() -> int:
    return torch.cuda.device_count()


@pytest.mark.slow
@pytest.mark.skipif(_gpus() < 1, reason="needs a GPU")
def test_a_model_saved_on_a_gpu_runs_where_there_is_none(tmp_path):
    from qewton.config.devices import cuda

    model = FCN(in_neurons=X, hidden_neurons=4, out_neurons=1, n_hidden_layers=1)
    model.to(cuda(0))
    expected = model(torch.ones(5, 2, device="cuda:0")).cpu()
    save(model, tmp_path / "model", replace=True)
    torch.save(expected, tmp_path / "expected.pt")
    script = textwrap.dedent(
        f"""
        import torch
        from qewton.config.saving.callables import load
        loaded = load({str(tmp_path / "model")!r})
        assert torch.allclose(loaded(torch.ones(5, 2)), torch.load({str(tmp_path / "expected.pt")!r}))
        """
    )
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]
