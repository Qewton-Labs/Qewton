"""Samples: reading data through its backend, without loading all of it."""

import numpy as np
import pytest

from qewton.backends import NumPyBackend
from qewton.backends.torch.base import TorchBackend
from qewton.config.dtypes import Float32, Float64


def torch_tensor(array, dtype=Float32):
    """`array` as a tensor of the torch backend."""
    return TorchBackend.from_numpy(np.asarray(array), dtype)
from qewton.equations import Samples
from qewton.equations.model import ListSamples, StackedSamples
from qewton.equations.model.samples import PROBE


class Lazy:
    """A sequence that loads each sample on access and counts the loads."""

    def __init__(self, shapes, make=np.zeros):
        self.shapes = shapes
        self.make = make
        self.loads = 0

    def __len__(self):
        return len(self.shapes)

    def __getitem__(self, index):
        self.loads += 1
        return self.make(self.shapes[index])


class TestTensors:
    def test_a_numpy_array_holds_one_sample_per_entry(self):
        data = np.zeros((10, 64, 1))
        samples = Samples.of(data)
        assert (len(samples), samples.backend) == (10, NumPyBackend)
        assert samples.shapes == {(64, 1)} and samples.complete
        assert samples.in_memory and isinstance(samples, StackedSamples)
        assert (samples.nbytes, samples.nbytes_exact) == (data.nbytes, True)

    def test_a_torch_tensor_is_read_by_the_torch_backend(self):
        data = torch_tensor(np.ones((5, 8, 2)))
        samples = Samples.of(data)
        assert samples.backend is TorchBackend
        assert isinstance(samples[0], TorchBackend.default_dtype)
        assert isinstance(samples.array(0), np.ndarray)
        assert samples.nbytes == 5 * 8 * 2 * 4

    def test_a_memory_map_is_read_on_access(self, tmp_path):
        np.save(tmp_path / "u.npy", np.zeros((4, 3)))
        samples = Samples.of(np.load(tmp_path / "u.npy", mmap_mode="r"))
        assert not samples.in_memory and samples.shapes == {(3,)}

    def test_samples_already_read_are_kept(self):
        samples = Samples.of(np.zeros((2, 3)))
        assert Samples.of(samples) is samples


class TestLists:
    def test_a_list_may_hold_samples_of_different_shapes(self):
        samples = Samples.of([np.zeros((n, 2)) for n in (10, 20, 10)])
        assert samples.shapes == {(10, 2), (20, 2)} and samples.complete
        assert samples.nbytes == 8 * 2 * 40 and isinstance(samples, ListSamples)

    def test_a_list_of_numbers_is_one_array(self):
        samples = Samples.of([0.1, 0.2, 0.3])
        assert isinstance(samples, StackedSamples) and samples.shapes == {()}
        assert samples.array(1) == 0.2

    def test_lists_of_torch_tensors(self):
        samples = Samples.of((torch_tensor(np.zeros(3)), torch_tensor(np.zeros(4))))
        assert samples.backend is TorchBackend and len(samples) == 2


class TestLazySequences:
    def test_only_a_few_samples_are_read_for_their_shapes(self):
        source = Lazy([(50, 1)] * 1000)
        samples = Samples.of(source)
        assert samples.shapes == {(50, 1)}
        assert len(samples.probed) == PROBE and not samples.complete
        assert samples.nbytes == 1000 * 50 * 8 and not samples.nbytes_exact
        assert source.loads <= PROBE + 2  # the probe, and the first sample to check it
        assert not samples.in_memory

    def test_a_short_sequence_is_read_whole(self):
        samples = Samples.of(Lazy([(3,), (4,)]))
        assert samples.shapes == {(3,), (4,)} and samples.complete

    def test_one_file_per_sample(self, tmp_path):
        paths = []
        for i in range(3):
            np.save(tmp_path / f"{i}.npy", np.full((5, 2), i, dtype=float))
            paths.append(tmp_path / f"{i}.npy")
        samples = Samples.from_files(paths)
        assert len(samples) == 3 and samples.shapes == {(5, 2)}
        assert samples.array(2)[0, 0] == 2.0 and not samples.in_memory

    def test_files_saved_by_another_backend(self, tmp_path):
        TorchBackend.save_data(torch_tensor(np.ones(4)), tmp_path / "0.pt")
        samples = Samples.from_files([tmp_path / "0.pt"], backend=TorchBackend)
        assert samples.shapes == {(4,)}

    def test_a_subsample_is_drawn_without_replacement(self):
        samples = Samples.of(np.arange(100.0)[:, None])
        indices, arrays = samples.subsample(10, seed=1)
        assert len(set(indices)) == 10 and list(indices) == sorted(indices)
        assert [a[0] for a in arrays] == list(map(float, indices))
        assert samples.subsample(10, seed=1)[0] == indices
        assert len(samples.subsample(500)[0]) == 100

    def test_samples_of_one_length_draw_the_same_indices(self):
        a, b = Samples.of(np.zeros((50, 3))), Samples.of([np.ones(2)] * 50)
        assert a.indices(10, seed=4) == b.indices(10, seed=4)
        assert a.indices(80) == tuple(range(50))

    @pytest.mark.parametrize(
        ("data", "backend", "kind"),
        [
            (np.arange(6.0).reshape(2, 3), TorchBackend, TorchBackend.default_dtype),
            (torch_tensor(np.arange(6.0).reshape(2, 3)), NumPyBackend, np.ndarray),
            (torch_tensor(np.arange(6.0).reshape(2, 3)), TorchBackend, TorchBackend.default_dtype),
            ([1.0, 2.0], TorchBackend, TorchBackend.default_dtype),
        ],
    )
    def test_a_sample_as_a_tensor_of_a_backend(self, data, backend, kind):
        sample = Samples.of(data).tensor(1, backend)
        assert isinstance(sample, kind)
        assert np.asarray(backend.to_numpy(sample)).dtype == np.float64


class TestRefused:
    @pytest.mark.parametrize(
        ("data", "error", "message"),
        [
            ("u.npy", TypeError, "from_files"),
            ({"u": np.zeros(3)}, TypeError, "one array per function"),
            (np.asarray(1.0), ValueError, "single value"),
            (np.zeros((0, 3)), ValueError, "No samples"),
            ([], ValueError, "No samples"),
            (np.array(["a", "b"]), TypeError, "must be numbers"),
            ([[1.0, 2.0], [3.0]], TypeError, "different lengths"),
            ([np.zeros(2), torch_tensor(np.zeros(2))], TypeError, "several backends"),
            (Lazy([(2,)], make=lambda s: (np.zeros(s), 1)), TypeError, "not a tensor"),
            (object(), TypeError, "Cannot read samples"),
        ],
    )
    def test_data_that_cannot_be_read(self, data, error, message):
        with pytest.raises(error, match=message):
            Samples.of(data)

    def test_a_pandas_frame_indexes_by_column(self):
        pandas = pytest.importorskip("pandas")
        with pytest.raises(TypeError, match="to_numpy"):
            Samples.of(pandas.DataFrame({"a": [1.0, 2.0]}))
