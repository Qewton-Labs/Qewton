"""Test matrix of the batches of a data set with groups: shuffled or not ×
device × backend, on samples of several meshes.

The value of a sample on every vertex is its number, so a batch shows which
samples it holds. The data set is written as a user writes one: what it
holds and how to take a batch of it, nothing about order, splits, ranks or
devices.
"""

import numpy as np
import pytest
import torch
from backend_registry import BACKEND_PARAMS

from qewton.backends.moving import on_device
from qewton.config.axes import AxesDim, BatchAxes, FeatureAxes, GeometryAxes
from qewton.config.data_configurations import DataConfiguration
from qewton.config.devices import cpu, cuda
from qewton.config.dtypes import Float32
from qewton.config.variables import Variable
from qewton.data.dataloaders.data_loader import DataLoader
from qewton.data.datasets import DataSet
from qewton.geometries.discrete.mesh import Mesh
from qewton.optim.base import EvaluationPhase

TRAIN, VALIDATION = EvaluationPhase.TRAIN, EvaluationPhase.VALIDATION
SAMPLES_PER_MESH = [50, 7, 23, 1, 16]
DEVICES = [cpu] + ([cuda(0)] if torch.cuda.is_available() else [])


class MeshSamples(DataSet):
    """Samples of `u` on strips of triangles, one strip of 4 + m vertices
    per entry m of `samples_per_mesh`."""

    def __init__(self, backend, samples_per_mesh):
        self.backend = backend
        self.meshes = [
            on_device(
                Mesh([[float(i), float(i % 2)] for i in range(4 + m)], [[i, i + 1, i + 2] for i in range(2 + m)],
                     backend=backend),
                cpu,
            )
            for m in range(len(samples_per_mesh))
        ]
        self.mesh_of_sample = np.repeat(np.arange(len(samples_per_mesh)), samples_per_mesh)

    @property
    def data_configs(self):
        points = GeometryAxes(shape=(AxesDim(None),))
        return [
            DataConfiguration(BatchAxes(AxesDim(None)), points, FeatureAxes(Variable("u", 1))),
            DataConfiguration(dtype=Mesh),
        ]

    @property
    def names(self):
        return ["u", "mesh"]

    @property
    def groups(self):
        return self.mesh_of_sample

    def __len__(self):
        return len(self.mesh_of_sample)

    def get_batch(self, idcs):
        mesh = self.meshes[self.mesh_of_sample[idcs[0]]]
        values = np.broadcast_to(np.asarray(idcs, np.float32)[:, None, None], (len(idcs), mesh.vertex_count, 1))
        return [self.backend.build_tensor(values.copy(), Float32), mesh]


def _loader(backend, device, shuffle, samples_per_mesh=SAMPLES_PER_MESH, **kwargs):
    if backend.__name__ == "NumPyBackend" and device != cpu:
        pytest.skip("NumPy holds data on the CPU only")
    loader = DataLoader(MeshSamples(backend, samples_per_mesh), shuffle_data=shuffle, shuffle_seed=0, **kwargs)
    loader.to(device)
    return loader


def _take(loader, phase=TRAIN):
    """The samples of the next batch and the number of its mesh, checked to
    fit each other and to lie on the loader's device."""
    loader.set_mode(phase)
    u, mesh = loader.forward()
    backend, data = loader.backend, loader.data_set
    assert backend.device_of(u) == backend.device_of(mesh.vertices) == loader.device
    samples = backend.to_numpy(u)[:, 0, 0].astype(int)
    assert u.shape[1] == mesh.vertex_count
    assert set(data.mesh_of_sample[samples]) == {mesh.vertex_count - 4}
    return samples.tolist(), mesh


@pytest.mark.parametrize("device", DEVICES, ids=str)
@pytest.mark.parametrize("shuffle", [True, False], ids=["shuffled", "in order"])
@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_an_epoch_takes_every_sample_once_mesh_by_mesh(backend, shuffle, device):
    loader = _loader(backend, device, shuffle, batch_size=8, splitting_ratio=(0.7, 0.3, 0.0))
    for phase in (TRAIN, VALIDATION):
        split = loader.samples_in(phase)
        n_batches = len(loader.epoch_batches(split, 8, phase, 0, np.random.default_rng(0)))
        for _ in range(2):
            batches = [_take(loader, phase)[0] for _ in range(n_batches)]
            assert max(map(len, batches)) <= 8
            assert sorted(i for batch in batches for i in batch) == sorted(split.tolist())


@pytest.mark.parametrize("device", DEVICES, ids=str)
@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_batches_of_a_mesh_share_it_and_leave_the_data_where_it_is(backend, device):
    loader = _loader(backend, device, False, batch_size=16)
    meshes = [_take(loader)[1] for _ in range(4)]  # 16, 16, 16, 2 samples of the first mesh
    assert all(mesh is meshes[0] for mesh in meshes)
    assert (meshes[0] is loader.data_set.meshes[0]) == (device == cpu)
    assert all(backend.device_of(mesh.vertices) == cpu for mesh in loader.data_set.meshes)


@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_batches_and_ports(backend):
    loader = _loader(backend, cpu, True, batch_size=16)
    assert loader.training_batches == len(loader) == 4 + 1 + 2 + 1 + 1
    assert [port.name for port in loader.output_ports] == ["u", "mesh"]
    sizes = {}
    for _ in range(len(loader)):
        samples, mesh = _take(loader)
        sizes.setdefault(mesh.vertex_count - 4, []).append(len(samples))
    assert {m: sorted(s, reverse=True) for m, s in sizes.items()} == {
        0: [16, 16, 16, 2], 1: [7], 2: [16, 7], 3: [1], 4: [16]
    }


@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_the_defaults_of_a_data_set_come_from_its_batches(backend):
    data = MeshSamples(backend, [3])
    u, mesh = data[1]
    assert tuple(u.shape) == (4, 1) and mesh is data.meshes[0]
    for u, _ in (data[1:3], data.get_continuous_batch(1, 3)):
        assert backend.to_numpy(u)[:, 0, 0].tolist() == [1, 2]
    assert tuple(data.load_complete_data(variable="u").shape) == (3, 4, 1)


def _over_two_ranks(backend, samples_per_mesh):
    """The loader of one process and those of two ranks."""
    loaders = [_loader(backend, cpu, True, samples_per_mesh=samples_per_mesh, batch_size=4) for _ in range(3)]
    for rank, loader in enumerate(loaders[1:]):
        loader.provide_part(rank, 2)
    return loaders


@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_the_parts_of_the_ranks_make_up_each_batch(backend):
    whole, *ranks = _over_two_ranks(backend, [10, 7])  # ends of 2 and 3 samples
    for _ in range(2 * whole.training_batches):
        assert [i for loader in ranks for i in _take(loader)[0]] == _take(whole)[0]


@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_a_mesh_ending_in_fewer_samples_than_ranks_raises_at_the_first_batch(backend):
    _, *ranks = _over_two_ranks(backend, [10, 9])  # an end of 1 sample
    for loader in ranks:
        with pytest.raises(ValueError, match="provides 1 samples, fewer than its 2 ranks"):
            _take(loader)
