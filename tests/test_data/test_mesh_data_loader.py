"""Tests of the MeshDataLoader: batches of one mesh each, with the mesh on a
port of its own.

Until MeshDataset is finished, the tests use `_ToyMeshDataset`, which only
provides what the loader uses: `meshes`, `mesh_index` and `get_batch`. The
value of a sample on every vertex is its index, so a batch tells which
samples it holds.
"""

from typing import Annotated

import numpy as np
import pytest
import torch

from qewton.backends import TensorType
from qewton.backends.torch.base import TorchBackend
from qewton.config.axes import AxesDim, BatchAxes, EllipsisAxes, FeatureAxes, GeometryAxes
from qewton.config.data_configurations import DataConfiguration
from qewton.config.variables import Variable
from qewton.data.dataloaders.data_loader import DataLoader
from qewton.data.dataloaders.mesh_data_loader import MeshDataLoader
from qewton.data.datasets.array_data.base import ArrayLikeDataSet
from qewton.data.datasets.mesh_data.meshdataset import MeshDataset
from qewton.geometries.discrete.meshes.mesh import Mesh
from qewton.graphs.graphs import Graph
from qewton.graphs.nodes import Node
from qewton.optim.base import EvaluationPhase

TRAIN, VALIDATION, TEST = EvaluationPhase.TRAIN, EvaluationPhase.VALIDATION, EvaluationPhase.TEST


def _strip_mesh(n_vertices: int) -> Mesh:
    """A strip of triangles with `n_vertices` vertices."""
    vertices = [[float(i), float(i % 2)] for i in range(n_vertices)]
    cells = [[i, i + 1, i + 2] for i in range(n_vertices - 2)]
    return Mesh(vertices, cells, backend=TorchBackend)


class _ToyMeshDataset(MeshDataset):
    """A stand-in for MeshDataset with one variable `name`, whose value on
    every vertex is the index of the sample (offset by `first`)."""

    def __init__(self, samples_per_mesh: list[int], name: str = "f", first: int = 0):
        self.meshes = [_strip_mesh(4 + m) for m in range(len(samples_per_mesh))]
        self.mesh_index = np.repeat(np.arange(len(samples_per_mesh)), samples_per_mesh)
        self.backend = TorchBackend
        self.variable = Variable(name, 1)
        self.first = first

    @property
    def data_configs(self):
        return [
            DataConfiguration(
                BatchAxes(AxesDim(len(self))),
                GeometryAxes(shape=(None,)),
                FeatureAxes(self.variable),
            )
        ]

    def __len__(self):
        return len(self.mesh_index)

    def get_batch(self, idcs):
        idcs = np.asarray(idcs)
        meshes = np.unique(self.mesh_index[idcs])
        assert len(meshes) == 1, f"A batch on the meshes {meshes.tolist()}."
        n_vertices = self.meshes[meshes[0]].vertex_count
        values = torch.tensor(idcs + self.first, dtype=torch.float32)
        return [values[:, None, None].expand(-1, n_vertices, 1)]

    def __getitem__(self, idx):
        return [b[0] for b in self.get_batch([idx])]

    def get_continuous_batch(self, start_idx, end_idx):
        return self.get_batch(np.arange(start_idx, end_idx))

    def load_complete_data(self, variable=None, data_item=None):
        raise NotImplementedError


def _samples(values: torch.Tensor) -> list[int]:
    """The samples of a batch of `_ToyMeshDataset` values."""
    return values[:, 0, 0].long().tolist()


def _pass(loader: MeshDataLoader, phase: EvaluationPhase, n_batches: int) -> list[tuple]:
    """`n_batches` batches of `phase`, each as (samples, mesh)."""
    loader.set_mode(phase)
    return [(_samples(f), mesh) for f, mesh in (loader.forward() for _ in range(n_batches))]


SAMPLES = [50, 7, 23, 1, 16]


class TestConstruction:
    def test_rejects_other_data_sets(self):
        x = Variable("x", 1)
        data = ArrayLikeDataSet(
            torch.zeros(10, 1), DataConfiguration(BatchAxes(AxesDim(10)), FeatureAxes(x))
        )
        with pytest.raises(TypeError, match="MeshDataset"):
            MeshDataLoader(data, batch_size=2)
        with pytest.raises(TypeError, match="test_data_set"):
            MeshDataLoader(_ToyMeshDataset([4]), batch_size=2, test_data_set=data)

    def test_rejects_a_variable_named_mesh(self):
        with pytest.raises(ValueError, match="'mesh'"):
            MeshDataLoader(_ToyMeshDataset([4], name="mesh"), batch_size=2)

    def test_ports_are_the_variables_then_the_mesh(self):
        loader = MeshDataLoader(_ToyMeshDataset([4]), batch_size=2)
        assert [port.name for port in loader.output_ports] == ["f", "mesh"]
        assert loader.mesh_port.data_configuration.dtype is Mesh


class TestBatches:
    @pytest.mark.parametrize("shuffle", [True, False])
    def test_every_batch_lies_on_one_mesh_and_every_sample_comes_once(self, shuffle):
        data = _ToyMeshDataset(SAMPLES)
        loader = MeshDataLoader(
            data, batch_size=8, splitting_ratio=(0.7, 0.3, 0.0),
            shuffle_data=shuffle, shuffle_seed=0,
        )
        for phase in (TRAIN, VALIDATION):
            split = sorted(loader._permutation_splits[phase].tolist())
            n_batches = MeshDataLoader._batch_count(data, np.array(split), 8)
            for _ in range(3):  # three epochs
                batches = _pass(loader, phase, n_batches)
                for samples, mesh in batches:
                    assert len(samples) <= 8
                    assert {data.mesh_index[s] for s in samples} == {data.meshes.index(mesh)}
                assert sorted(s for samples, _ in batches for s in samples) == split

    def test_the_batches_of_a_mesh_are_cut_as_in_the_prototype(self):
        loader = MeshDataLoader(_ToyMeshDataset(SAMPLES), batch_size=16, shuffle_seed=0)
        sizes: dict[int, list[int]] = {}
        for samples, mesh in _pass(loader, TRAIN, loader.training_batches):
            sizes.setdefault(mesh.vertex_count - 4, []).append(len(samples))
        assert {m: sorted(s, reverse=True) for m, s in sizes.items()} == {
            0: [16, 16, 16, 2], 1: [7], 2: [16, 7], 3: [1], 4: [16]
        }

    def test_the_batch_counts_agree(self):
        loader = MeshDataLoader(_ToyMeshDataset(SAMPLES), batch_size=16, shuffle_seed=0)
        assert loader.training_batches == len(loader) == 4 + 1 + 2 + 1 + 1
        # after a pass, the next batch is the first of a new epoch
        first_epoch = _pass(loader, TRAIN, loader.training_batches)
        assert sorted(s for b, _ in first_epoch for s in b) == list(range(sum(SAMPLES)))

    def test_the_training_count_follows_the_split(self):
        data = _ToyMeshDataset(SAMPLES)
        loader = MeshDataLoader(data, batch_size=8, splitting_ratio=(0.5, 0.5, 0.0), shuffle_seed=1)
        train = loader._permutation_splits[TRAIN]
        counts = np.bincount(data.mesh_index[train], minlength=len(SAMPLES))
        assert loader.training_batches == sum(-(-c // 8) for c in counts)


class TestOrder:
    def test_the_order_is_reproducible_with_a_seed(self):
        def epochs(seed):
            loader = MeshDataLoader(_ToyMeshDataset(SAMPLES), batch_size=8, shuffle_seed=seed)
            return [s for s, _ in _pass(loader, TRAIN, 3 * loader.training_batches)]

        assert epochs(3) == epochs(3)
        assert epochs(3) != epochs(4)

    def test_epochs_differ_and_meshes_are_interleaved(self):
        loader = MeshDataLoader(_ToyMeshDataset(SAMPLES), batch_size=8, shuffle_seed=0)
        n = loader.training_batches
        batches = _pass(loader, TRAIN, 2 * n)
        assert [s for s, _ in batches[:n]] != [s for s, _ in batches[n:]]
        meshes = [mesh.vertex_count for _, mesh in batches[:n]]
        assert meshes != sorted(meshes)

    def test_without_shuffling_the_batches_come_mesh_by_mesh(self):
        loader = MeshDataLoader(_ToyMeshDataset([5, 3]), batch_size=2, shuffle_data=False)
        batches = [s for s, _ in _pass(loader, TRAIN, 2 * loader.training_batches)]
        assert batches == [[0, 1], [2, 3], [4], [5, 6], [7]] * 2

    def test_validation_in_between_does_not_change_the_training_order(self):
        def training(with_validation):
            loader = MeshDataLoader(
                _ToyMeshDataset(SAMPLES), batch_size=8, splitting_ratio=(0.7, 0.3, 0.0),
                shuffle_seed=5,
            )
            order = []
            for _ in range(2 * loader.training_batches):
                order += _pass(loader, TRAIN, 1)
                if with_validation:
                    _pass(loader, VALIDATION, 2)
            return [s for s, _ in order]

        assert training(True) == training(False)

    def test_a_repeated_step_gets_the_same_batch(self):
        loader = MeshDataLoader(_ToyMeshDataset(SAMPLES), batch_size=8, shuffle_seed=0)
        loader.set_mode(TRAIN)
        loader.set_step(7)
        first, again = loader.forward(), loader.forward()
        assert first[0] is again[0] and first[1] is again[1]
        loader.set_step(8)
        assert _samples(loader.forward()[0]) != _samples(first[0])


class TestTestDataSet:
    def test_the_test_phase_takes_batches_of_the_test_data_set(self):
        loader = MeshDataLoader(
            _ToyMeshDataset(SAMPLES), batch_size=4,
            test_data_set=_ToyMeshDataset([3, 6], first=1000), shuffle_seed=0,
        )
        test_data = loader.test_data_set
        batches = _pass(loader, TEST, 1 + 2)
        assert sorted(s for b, _ in batches for s in b) == list(range(1000, 1009))
        assert all(any(mesh is m for m in test_data.meshes) for _, mesh in batches)


class _VertexCount(Node):
    """The number of vertices of the mesh, on every vertex of every sample;
    checks that values and mesh belong together."""

    ellipsis_axes = EllipsisAxes()

    def forward(
        self,
        values: Annotated[TensorType, DataConfiguration(ellipsis_axes)],
        mesh: Mesh,
    ) -> Annotated[TensorType, DataConfiguration(ellipsis_axes)]:
        assert values.shape[1] == mesh.vertex_count
        return values * 0 + mesh.vertex_count


class TestInAGraph:
    def test_a_node_gets_the_mesh_of_each_batch(self):
        loader = MeshDataLoader(_ToyMeshDataset(SAMPLES), batch_size=8, shuffle_seed=0)
        node = _VertexCount()
        graph = Graph()
        graph.connect(loader.output_ports[0], node.input_ports[0])
        graph.connect(loader.mesh_port, node.input_ports[1])
        graph.setup()
        seen = set()
        for step in range(loader.training_batches):
            graph.run(TRAIN, step=step)
            counts = graph.value_of(node.output_ports[0])
            assert torch.all(counts == counts.shape[1])
            seen.add(counts.shape[1])
        assert seen == {4, 5, 6, 7, 8}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
class TestDevice:
    def test_meshes_and_values_are_on_the_device(self):
        data = _ToyMeshDataset(SAMPLES)
        data.meshes[0].hierarchy(2)
        loader = MeshDataLoader(data, batch_size=8, shuffle_seed=0)
        loader.to("cuda")
        assert all(mesh.vertices.is_cuda for mesh in data.meshes)
        assert data.meshes[0].hierarchy(2)[1].vertices.is_cuda
        loader.set_mode(TRAIN)
        values, mesh = loader.forward()
        assert values.is_cuda and mesh.vertices.is_cuda


def test_a_pass_in_the_always_phase_keeps_the_splits():
    """A plain DataLoader: reshuffling the ALWAYS split must not move samples
    between the training and validation splits."""
    x = Variable("x", 1)
    data = ArrayLikeDataSet(
        torch.arange(10, dtype=torch.float32)[:, None],
        DataConfiguration(BatchAxes(AxesDim(10)), FeatureAxes(x)),
    )
    loader = DataLoader(data, batch_size=5, splitting_ratio=(0.6, 0.4, 0.0), shuffle_seed=0,
                        drop_last=False)
    validation = sorted(loader._permutation_splits[VALIDATION].tolist())
    loader.set_mode(EvaluationPhase.ALWAYS)
    for _ in range(3):
        loader.forward()
    assert sorted(loader._permutation_splits[VALIDATION].tolist()) == validation
