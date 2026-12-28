"""Test matrix of loaders that put their batches together themselves
(`DataLoader.epoch_batches`): loader × place of data and loader × backend,
each on its own, over two ranks, repeated, copied and in a compiled step.

Every row of the data holds its own index, so a batch shows which samples it
took. The loaders are written as a user writes them: one method, nothing
about ranks, transfers or devices.
"""

import copy
import pickle

import numpy as np
import pytest
import torch
from backend_registry import BACKEND_PARAMS

from qewton.config.axes import BatchAxes, FeatureAxes
from qewton.config.data_configurations import DataConfiguration
from qewton.config.devices import cpu, cuda
from qewton.config.dtypes import Float32
from qewton.config.variables import Variable
from qewton.data.dataloaders.data_loader import DataLoader
from qewton.data.datasets.array_data.base import ArrayLikeDataSet
from qewton.optim.base import EvaluationPhase

TRAIN, VALIDATION = EvaluationPhase.TRAIN, EvaluationPhase.VALIDATION
N = 40
LABELS = np.array([0] * 30 + [1] * 10)
PLACES = [(cpu, cpu)] + ([(cpu, cuda(0)), (cuda(0), cuda(0))] if torch.cuda.is_available() else [])


class BalancedLoader(DataLoader):
    """Training batches with as many samples of each class."""

    def __init__(self, data_set, labels=LABELS, **settings):
        super().__init__(data_set, **settings)
        self.labels = labels

    def epoch_batches(self, samples, batch_size, phase, epoch, rng):
        if phase != TRAIN:
            return super().epoch_batches(samples, batch_size, phase, epoch, rng)
        labels = self.labels[samples]
        classes = np.unique(labels)
        n = batch_size // len(classes)
        return [
            np.concatenate([rng.choice(samples[labels == c], n) for c in classes])
            for _ in range(len(samples) // batch_size)
        ]


class CurriculumLoader(DataLoader):
    """Small sample numbers first: every epoch draws from more of them."""

    def epoch_batches(self, samples, batch_size, phase, epoch, rng):
        known = np.sort(samples)[: 8 * (epoch + 1)]
        return [rng.choice(known, batch_size, replace=False) for _ in range(3)]


class SizesLoader(DataLoader):
    """Batches of different sizes."""

    def epoch_batches(self, samples, batch_size, phase, epoch, rng):
        return np.split(rng.permutation(samples)[:12], [2, 7])


def check_balanced(epochs):
    assert all((LABELS[batch] == 1).sum() == 4 and len(batch) == 8 for epoch in epochs for batch in epoch)


def check_curriculum(epochs):
    for number, epoch in enumerate(epochs):
        assert max(map(max, epoch)) < 8 * (number + 1)


def check_sizes(epochs):
    assert all([len(batch) for batch in epoch] == [2, 5, 5] for epoch in epochs)


#: loader class: (batches per epoch, check of its epochs)
LOADERS = {
    BalancedLoader: (4, check_balanced),
    CurriculumLoader: (3, check_curriculum),
    SizesLoader: (3, check_sizes),
}


def _loader(cls, backend, place=(cpu, cpu), **settings):
    if backend.__name__ == "NumPyBackend" and place != (cpu, cpu):
        pytest.skip("NumPy holds data on the CPU only")
    rows = backend.build_tensor(np.arange(N, dtype=np.float32).reshape(N, 1), Float32, place[0])
    data = ArrayLikeDataSet([rows], [DataConfiguration(BatchAxes(N), FeatureAxes(Variable("x", 1)))], backend)
    shuffle = cls is not CurriculumLoader
    splits = (0.8, 0.2, 0.0)
    loader = cls(data, batch_size=8, splitting_ratio=splits, shuffle_data=shuffle, shuffle_seed=1, **settings)
    loader.to(place[1])
    loader.build()
    return loader


def _take(loader, phase=TRAIN):
    loader.set_mode(phase)
    x = loader.forward()
    assert loader.backend.device_of(x) == loader.device
    return loader.backend.to_numpy(x)[:, 0].astype(int).tolist()


def _epochs(loader, n=3):
    return [[_take(loader) for _ in range(loader.training_batches)] for _ in range(n)]


@pytest.mark.parametrize("place", PLACES, ids=lambda place: f"{place[0]}->{place[1]}")
@pytest.mark.parametrize("cls", LOADERS)
@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_batches_are_those_of_the_loader(backend, cls, place):
    loader = _loader(cls, backend, place)
    per_epoch, check = LOADERS[cls]
    assert loader.training_batches == per_epoch
    epochs = _epochs(loader)
    check(epochs)
    assert {i for epoch in epochs for batch in epoch for i in batch} <= set(loader.samples_in(TRAIN).tolist())


@pytest.mark.parametrize("place", PLACES, ids=lambda place: f"{place[0]}->{place[1]}")
@pytest.mark.parametrize("cls", LOADERS)
@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_a_compiled_step_takes_the_same_batches(backend, cls, place):
    loader = _loader(cls, backend, place)
    if not loader.runs_in_step:
        pytest.skip("the batch is gathered ahead of the step")
    expected = sum(_epochs(_loader(cls, backend, place)), [])
    loader.set_mode(TRAIN)
    for batch in expected:
        x = loader.forward_in_step(*loader.step_inputs())
        assert backend.to_numpy(x)[:, 0].astype(int).tolist() == batch


@pytest.mark.parametrize("cls", LOADERS)
@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_steps_copies_and_ranks_agree(backend, cls):
    loader = _loader(cls, backend)
    copies = {"copied": copy.deepcopy(loader), "pickled": pickle.loads(pickle.dumps(loader))}
    ranks = [_loader(cls, backend) for _ in range(2)]
    for rank, part in enumerate(ranks):
        part.provide_part(rank, 2)
    expected = sum(_epochs(loader), [])
    for name, other in copies.items():
        assert sum(_epochs(other), []) == expected, name
    assert [sum((_take(part) for part in ranks), []) for _ in expected] == expected
    for step in (5, 0, 5, 2):
        loader.set_step(step)
        assert _take(loader) == expected[step]


@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_other_phases_can_keep_the_standard_batches(backend):
    own, standard = _loader(BalancedLoader, backend), _loader(DataLoader, backend)
    assert [_take(own, VALIDATION) for _ in range(3)] == [_take(standard, VALIDATION) for _ in range(3)]


#: batches of an epoch, given its samples and number: the error and the
#: batch it is raised at (the first batch of epoch 1 is started with the last
#: of epoch 0)
WRONG = {
    "samples of another phase": (lambda s, e: [np.setdiff1d(np.arange(N), s)[:4]] * 2, "not of their phase", 0),
    "a batch without samples": (lambda s, e: [s[:4], s[:0]], "Batch 1 of epoch 0 has no samples", 0),
    "no batches": (lambda s, e: [], "fewer than one batch", 0),
    "another number of batches": (lambda s, e: [s[:4]] * (2 + e), "Epoch 1 has 3 batches, the first one 2", 1),
    "fewer samples than ranks": (lambda s, e: [s[:4], s[:1]], "provides 1 samples, fewer than its 2 ranks", 0),
}


@pytest.mark.parametrize("case", WRONG)
@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_batches_no_training_can_take_raise(backend, case):
    batches, message, at = WRONG[case]

    class WrongLoader(DataLoader):
        def epoch_batches(self, samples, batch_size, phase, epoch, rng):
            return batches(samples, epoch)

    loader = _loader(WrongLoader, backend)
    loader.provide_part(0, 2)
    for _ in range(at):
        _take(loader)
    with pytest.raises(ValueError, match=message):
        _take(loader)
