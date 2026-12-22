"""A dict or a list as the root of a save: their items are saved as any
attribute is, and objects shared between them stay shared."""

import pytest

from qewton.algorithms import FCN
from qewton.config import Variable
from qewton.config.saving.callables import load, save
from qewton.graphs import Graph


@pytest.fixture
def shared():
    u, x = Variable("u", 1), Variable("x", 2)
    model = FCN(in_neurons=x, hidden_neurons=4, out_neurons=u, n_hidden_layers=1)
    first, second = Graph(), Graph()
    first.add_node(model)
    second.add_node(model)
    return model, first, second


def test_a_dict_is_saved_and_loaded(tmp_path, shared):
    _, first, second = shared
    save(
        {"format": 1, "graphs": [["G1", "Interior", first], ["G2", "Boundary", second]]},
        tmp_path / "p",
    )
    loaded = load(tmp_path / "p")
    assert loaded["format"] == 1
    assert [g[:2] for g in loaded["graphs"]] == [["G1", "Interior"], ["G2", "Boundary"]]
    (a,) = loaded["graphs"][0][2].nodes
    (b,) = loaded["graphs"][1][2].nodes
    assert isinstance(a, FCN)
    assert a is b


def test_a_list_is_saved_and_loaded(tmp_path, shared):
    model, first, second = shared
    save([first, second, model], tmp_path / "p")
    first_, second_, model_ = load(tmp_path / "p")
    assert next(iter(first_.nodes)) is model_
    assert next(iter(second_.nodes)) is model_


def test_a_value_that_can_not_be_saved_is_named_by_its_owner(tmp_path):
    with pytest.raises(TypeError, match="object.*belongs to <class 'dict'>"):
        save({"value": object()}, tmp_path / "p")


def test_a_serializable_root_is_loaded_as_before(tmp_path, shared):
    _, first, _ = shared
    save(first, tmp_path / "p")
    assert isinstance(load(tmp_path / "p"), Graph)
