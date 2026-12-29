"""Test matrix of the batches a DataLoader takes: scenario × device × backend.

Every row of the data holds its own index, so a batch shows which samples
it took. Each scenario runs a sequence of steps (phase changes, batch size
changes, copies) and checks the batches against the splits: a phase goes
through its split in batches of its size, each sample once per epoch,
keeping its position while other phases run, and a batch started ahead
(see `TransferBackend`) never changes what a run takes, also when the
loader moves to another device.
"""

from __future__ import annotations

import copy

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

TRAIN, VALIDATION, PREDICT = EvaluationPhase.TRAIN, EvaluationPhase.VALIDATION, EvaluationPhase.PREDICT

N = 20
SPLITS = (0.5, 0.25, 0.25)  # train: 10 samples, validation: 5

#: (data device, loader device)
PLACES = [(cpu, None), (cpu, cpu)] + (
    [(cpu, cuda(0)), (cuda(0), cuda(0))] if torch.cuda.is_available() else []
)


def _loader(backend, place, batch_size=4, shuffle=True) -> DataLoader:
    """A loader taking every sample per epoch (`drop_last=False`), the
    shorter last batch included; `training_drops_the_rest` switches it."""
    source, target = place
    rows = np.arange(N, dtype=np.float32).reshape(N, 1)
    data = [backend.build_tensor(rows, Float32, source), backend.build_tensor(-rows, Float32, source)]
    configs = [
        DataConfiguration(BatchAxes(N), FeatureAxes(Variable("x", 1))),
        DataConfiguration(BatchAxes(N), FeatureAxes(Variable("u", 1))),
    ]
    loader = DataLoader(
        ArrayLikeDataSet(data, configs, backend),
        batch_size=batch_size,
        splitting_ratio=SPLITS,
        shuffle_data=shuffle,
        shuffle_seed=3,
        drop_last=False,
    )
    if target is not None:
        loader.to(target)
    loader.build()
    return loader


def _take(loader, phase=TRAIN) -> list[int]:
    """The sample indices of the next batch, checked to be on the loader's
    device and to belong together across the data items."""
    loader.set_mode(phase)
    x, u = loader.forward()
    backend = loader.backend
    if loader.device is not None:
        assert backend.device_of(x) == loader.device
    x, u = backend.to_numpy(x)[:, 0], backend.to_numpy(u)[:, 0]
    np.testing.assert_array_equal(u, -x)
    return [int(i) for i in x]


def _split(loader, phase) -> set[int]:
    return {int(i) for i in loader.samples_in(phase)}


def check_epochs_take_each_sample_once(loader):
    # 10 training samples in batches of 4: 4, 4, 2 per epoch
    for _ in range(3):
        batches = [_take(loader) for _ in range(3)]
        assert [len(batch) for batch in batches] == [4, 4, 2]
        taken = [i for batch in batches for i in batch]
        assert sorted(taken) == sorted(_split(loader, TRAIN))


def check_training_drops_the_rest(loader):
    # drop_last: 10 training samples in batches of 4: 4, 4 per epoch;
    # validation takes all its 5 samples: 4, 1
    loader.drop_last = True
    for _ in range(3):
        batches = [_take(loader) for _ in range(2)]
        assert [len(batch) for batch in batches] == [4, 4]
        taken = [i for batch in batches for i in batch]
        assert len(set(taken)) == 8 and set(taken) <= _split(loader, TRAIN)
    validation = [_take(loader, VALIDATION) for _ in range(2)]
    assert [len(batch) for batch in validation] == [4, 1]


def check_epochs_are_shuffled_anew(loader):
    epochs = [[i for _ in range(3) for i in _take(loader)] for _ in range(4)]
    assert len({tuple(epoch) for epoch in epochs}) > 1


def check_a_phase_change_takes_the_new_phase(loader):
    first = _take(loader)
    validation = _take(loader, VALIDATION)
    assert len(validation) == 4 and set(validation) <= _split(loader, VALIDATION)
    # coming back continues the training split where it was
    rest = [i for _ in range(2) for i in _take(loader)]
    assert sorted(first + rest) == sorted(_split(loader, TRAIN))


def check_each_phase_keeps_its_position(loader):
    # a validation run after every training step, as the trainer does
    taken = {TRAIN: [], VALIDATION: []}
    for _ in range(3):
        for phase in (TRAIN, VALIDATION):
            taken[phase].append(_take(loader, phase))
    assert sorted(i for batch in taken[TRAIN] for i in batch) == sorted(_split(loader, TRAIN))
    # validation: 5 samples in batches of 4, then the rest, then a new epoch
    assert [len(batch) for batch in taken[VALIDATION]] == [4, 1, 4]
    assert sorted(taken[VALIDATION][0] + taken[VALIDATION][1]) == sorted(_split(loader, VALIDATION))


def check_a_batch_size_change_takes_effect_at_once(loader):
    _take(loader)
    next(h for h in loader.hyperparameters if h.name == "batch_size").set_value(3)
    assert len(_take(loader)) == 3  # batch 1 of the epochs of batches of 3
    epoch = [i for _ in range(2) for i in _take(loader)]
    assert len(set(epoch)) == 4 and set(epoch) <= _split(loader, TRAIN)


def check_a_step_gives_its_batch_again(loader):
    """Batch n is the one of step n, in any order of the steps, for a new
    loader too, and whatever other phases ran."""
    fresh = copy.deepcopy(loader)
    in_order = [_take(loader) for _ in range(7)]  # over two epochs
    for step in (5, 0, 3, 3, 6, 1):
        _take(fresh, VALIDATION)
        fresh.set_step(step)
        assert _take(fresh) == in_order[step]
        fresh.set_step(None)


def check_no_phase_moves_samples_between_splits(loader):
    splits = {phase: _split(loader, phase) for phase in (TRAIN, VALIDATION)}
    for _ in range(12):  # past the end of the data in every phase
        for phase in (PREDICT, TRAIN, VALIDATION):
            taken = _take(loader, phase)
            assert phase is PREDICT or set(taken) <= splits[phase]
    assert {phase: _split(loader, phase) for phase in splits} == splits


def check_a_copy_takes_the_batches_of_the_original(loader):
    _take(loader)
    copied = copy.deepcopy(loader)
    assert [_take(copied) for _ in range(4)] == [_take(loader) for _ in range(4)]


def check_a_device_change_moves_the_next_batch(loader):
    """The batch started ahead on the old device is not taken; the order
    goes on."""
    unmoved = copy.deepcopy(loader)
    first = _take(loader)
    gpu = torch.cuda.is_available() and loader.backend.__name__ != "NumPyBackend"
    loader.to(cpu if loader.device != cpu or not gpu else cuda(0))
    assert [first] + [_take(loader) for _ in range(3)] == [_take(unmoved) for _ in range(4)]


SCENARIOS = {
    name.removeprefix("check_"): check
    for name, check in dict(globals()).items()
    if name.startswith("check_")
}


@pytest.mark.parametrize("place", PLACES, ids=lambda place: f"{place[0]}->{place[1]}")
@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_batch_order(backend, scenario, place):
    if backend.__name__ == "NumPyBackend" and any(d not in (None, cpu) for d in place):
        pytest.skip("NumPy holds data on the CPU only")
    SCENARIOS[scenario](_loader(backend, place))


@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_without_shuffling_batches_follow_the_data(backend):
    loader = _loader(backend, (cpu, None), shuffle=False)
    assert [_take(loader) for _ in range(4)] == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9], [0, 1, 2, 3]]


@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_drop_last_needs_one_full_batch(backend):
    loader = _loader(backend, (cpu, None), batch_size=11)
    loader.drop_last = True
    with pytest.raises(ValueError, match="fewer than one batch"):
        _take(loader)


class CountingDataSet(ArrayLikeDataSet):
    """Counts the batches gathered and the orders placed."""

    started = 0
    placed = 0

    def get_batch(self, idcs):
        self.started += 1
        return super().get_batch(idcs)

    def placed_indices(self, order):
        self.placed += 1
        return super().placed_indices(order)


@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_each_batch_is_started_once_while_the_phase_stays(backend):
    loader = _loader(backend, (cpu, None))
    data_set = CountingDataSet(loader.data_set.load_complete_data(), loader.data_set.data_configs, backend)
    loader.data_set = data_set
    loader._setup_iteration()
    for _ in range(7):
        _take(loader)
    assert data_set.started == 8  # one ahead
    # 3 batches per epoch, 8 batches started: three epochs
    assert data_set.placed == 3
    _take(loader, VALIDATION)
    assert data_set.started == 10  # the one ahead belonged to training


@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_a_loader_of_format_version_4_keeps_its_splits(backend):
    """Files of version 4 hold the order as the splits left it, and
    positions and generators the loader no longer has."""
    loader = _loader(backend, (cpu, None))
    splits = {phase: _split(loader, phase) for phase in (TRAIN, VALIDATION)}
    del loader._next_batch
    loader.permutation = loader.permutation.tolist()
    loader.__dict__.update(_rng="{}", _phase_rngs="[]", _progress={TRAIN: 8}, _phase_data_sets={})
    loader.upgrade(4)
    assert {phase: _split(loader, phase) for phase in splits} == splits
    assert not {"_rng", "_phase_rngs", "_progress", "_phase_data_sets"} & set(vars(loader))
    assert len(_take(loader)) == 4
