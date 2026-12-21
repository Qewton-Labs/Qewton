import pytest

from qewton.config.variables import TimeVariable, Variable


class TestLeafNames:
    def test_a_leaf_returns_its_own_name(self):
        x = Variable("x", 1)
        assert x.leaf_names == {"x"}

    def test_a_composed_variable_returns_every_leaf_name(self):
        x, y, z = Variable("x", 1), Variable("y", 1), Variable("z", 1)
        assert (x * y * z).leaf_names == {"x", "y", "z"}

    def test_an_auto_expanded_variable_returns_its_component_names(self):
        pos = Variable("pos", 3)
        assert pos.leaf_names == {"pos_1", "pos_2", "pos_3"}


class TestQuantities:
    def test_a_leaf_is_one_quantity(self):
        u = Variable("u", 1)
        assert u.quantities == [u]

    def test_a_variable_with_its_own_components_is_one_quantity(self):
        v = Variable("v", 3)
        assert v.quantities == [v]

    def test_a_composed_variable_bundles_its_quantities(self):
        u, v, p = Variable("u", 1), Variable("v", 2), Variable("p", 1)
        assert (u * v * p).quantities == [u, v, p]


class TestQuantity:
    def test_a_component_belongs_to_its_quantity(self):
        x = Variable("x", 3)
        assert x.leaves[2].quantity is x

    def test_a_quantity_in_a_composition_stays_itself(self):
        t, x = Variable("t", 1), Variable("x", 2)
        t * x
        assert t.quantity is t
        assert x.leaves[0].quantity is x


class TestGetSlice:
    def test_a_vector_is_found_in_a_product_of_several_variables(self):
        u, p, v, r = (
            Variable("u", 1),
            Variable("p", 1),
            Variable("v", 2),
            Variable("r", 2),
        )
        assert (u * p * v * r).get_slice(v) == slice(2, 4)

    def test_a_leaf_is_found_at_any_depth(self):
        u, p, v = Variable("u", 1), Variable("p", 1), Variable("v", 2)
        assert (u * p * v).get_slice(v[1]) == slice(3, 4)


class TestPrune:
    def test_returns_the_same_object_when_nothing_is_dropped(self):
        """The whole point: a variable nothing needs to cut stays whole -
        confirmed by identity, not just structural equality."""
        pos = Variable("pos", 3)
        assert pos.prune({"pos_1", "pos_2", "pos_3"}) is pos

    def test_drops_a_leaf_not_in_keep_names(self):
        x, y = Variable("x", 1), Variable("y", 1)
        xy = x * y
        pruned = xy.prune({"x"})
        assert pruned is x

    def test_returns_none_when_everything_is_dropped(self):
        x, y = Variable("x", 1), Variable("y", 1)
        assert (x * y).prune(set()) is None

    def test_a_leaf_survives_or_not_on_its_own(self):
        x = Variable("x", 1)
        assert x.prune({"x"}) is x
        assert x.prune(set()) is None


class TestCompose:
    def test_a_single_leaf_is_returned_unchanged(self):
        x = Variable("x", 1)
        assert Variable.compose([x]) is x

    def test_multiple_leaves_are_composed_in_order(self):
        x, y = Variable("x", 1), Variable("y", 1)
        composed = Variable.compose([x, y])
        assert composed.leaves == [x, y]
        assert composed.dim == 2


# import pytest
# from qewton.config.variables import Variable


# def test_variable_init_default():
#     v = Variable()
#     assert v.is_empty


# def test_variable_init_single():
#     v = Variable("x", 5)
#     assert not v.is_empty
#     assert "x" in v
#     assert v["x"] == 5
#     assert v.dim == 5
#     assert v.shape == (5,)


# def test_variable_init_tuple_dim():
#     v = Variable("img", (3, 32, 32))
#     assert v.has_multiple_axes
#     assert v.dim == 3 * 32 * 32
#     assert v.shape == (3, 32, 32)


# def test_from_dict():
#     d = {"a": 2, "b": 3}
#     v = Variable.from_dict(d)
#     assert v["a"] == 2
#     assert v["b"] == 3
#     assert v.dim == 5
#     assert list(v.keys()) == ["a", "b"]


# def test_is_empty():
#     assert Variable().is_empty
#     assert not Variable("x", 1).is_empty
#     # A variable initialized with parameters is not empty even if dim is None
#     assert not Variable("x", None).is_empty


# def test_dim_calculation_mixed():
#     v = Variable.from_dict({"a": 10, "b": 20})
#     assert v.dim == 30


# def test_shape_property():
#     v1 = Variable("x", 10)
#     assert v1.shape == (10,)

#     v2 = Variable("x", (2, 5))
#     assert v2.shape == (2, 5)


# def test_add_variables():
#     v1 = Variable("a", 2)
#     v2 = Variable("b", 3)
#     v3 = v1 + v2
#     assert list(v3.keys()) == ["a", "b"]
#     assert v3.dim == 5
#     assert v3["a"] == 2
#     assert v3["b"] == 3


# def test_add_overlapping_names_raises():
#     v1 = Variable("a", 2)
#     v2 = Variable("a", 3)
#     with pytest.raises(ValueError, match="overlapping names"):
#         _ = v1 + v2


# def test_add_multiple_axes_raises():
#     v1 = Variable("a", (2, 2))
#     v2 = Variable("b", 3)
#     with pytest.raises(ValueError, match="multiple axes"):
#         _ = v1 + v2


# def test_unify_empty():
#     v_empty = Variable()
#     v = Variable("x", 10)
#     assert v_empty.unify(v) == v
#     assert v.unify(v_empty) == v


# def test_unify_identical():
#     v1 = Variable("x", 10)
#     v2 = Variable("x", 10)
#     v3 = v1.unify(v2)
#     assert v3["x"] == 10
#     assert len(v3) == 1


# def test_unify_dim_propagation():
#     v1 = Variable("x", None)
#     v2 = Variable("x", 10)
#     v3 = v1.unify(v2)
#     assert v3["x"] == 10


# def test_unify_mismatch_names_raises():
#     v1 = Variable("x", 10)
#     v2 = Variable("y", 10)
#     with pytest.raises(ValueError, match="names have to agree"):
#         v1.unify(v2)


# def test_unify_mismatch_dims_raises():
#     v1 = Variable("x", 10)
#     v2 = Variable("x", 20)
#     with pytest.raises(ValueError, match="dimensions have to agree"):
#         v1.unify(v2)


# def test_get_slice_simple():
#     v = Variable.from_dict({"a": 5, "b": 10})
#     # Slice for 'a' starts at 0
#     assert v.get_slice({"a": 5}) == [0, 1, 2, 3, 4]
#     # Slice for 'b' starts at 5
#     assert v.get_slice({"b": 10}) == list(range(5, 15))


# def test_get_slice_multi_axes():
#     v = Variable("x", (2, 3, 4))
#     # Multiple axes variables return full slices for all axes
#     assert v.get_slice({"x": (2, 3, 4)}) == (slice(None), slice(None), slice(None))


# def test_contains_str():
#     v = Variable.from_dict({"a": 5, "b": 10})
#     assert "a" in v
#     assert "c" not in v


# def test_contains_variable():
#     v = Variable.from_dict({"a": 5, "b": 10})
#     assert Variable("a", 5) in v
#     assert Variable("a", 6) not in v
#     assert Variable("c", 5) not in v


# def test_contains_invalid_type():
#     v = Variable("x", 5)
#     assert 123 not in v


# def test_getitem_single_name():
#     v = Variable.from_dict({"a": 5, "b": 10})
#     assert v["a"] == 5


# def test_getitem_list_of_names():
#     v = Variable.from_dict({"a": 5, "b": 10, "c": 15})
#     v_sub = v[["a", "c"]]
#     assert isinstance(v_sub, Variable)
#     assert list(v_sub.keys()) == ["a", "c"]
#     assert v_sub["a"] == 5
#     assert v_sub["c"] == 15


# def test_getitem_slice_of_names():
#     v = Variable.from_dict({"a": 1, "b": 2, "c": 3, "d": 4})
#     # Slicing from 'b' to 'd' (exclusive of 'd')
#     v_sub = v["b":"d"]
#     assert list(v_sub.keys()) == ["b", "c"]


# def test_getitem_slice_open_ended():
#     v = Variable.from_dict({"a": 1, "b": 2, "c": 3})
#     assert list(v[:"b"].keys()) == ["a"]
#     assert list(v["b":].keys()) == ["b", "c"]
#     assert list(v[:].keys()) == ["a", "b", "c"]


# def test_hash_logic():
#     v1 = Variable.from_dict({"a": 5, "b": 10})
#     v2 = Variable.from_dict({"a": 5, "b": 10})
#     v3 = Variable.from_dict({"b": 10, "a": 5})
#     assert hash(v1) == hash(v2)
#     # Order matters for hash string construction in this implementation
#     assert hash(v1) != hash(v3)


# def test_repr_output():
#     v = Variable("x", 5)
#     assert repr(v) == "Variable({'x': 5})"


# def test_mul_operator_behavior():
#     v1 = Variable("a", 1)
#     v2 = Variable("b", 2)
#     v3 = v1 * v2
#     assert v3.dim == 3
#     assert list(v3.keys()) == ["a", "b"]


# def test_check_static_helper():
#     v1 = Variable("x", 10)
#     v2 = Variable("x", 10)
#     v_none = Variable("x", None)

#     assert Variable.check(v1, v2, "x", "x") == 10
#     assert Variable.check(v_none, v1, "x", "x") == 10
#     assert Variable.check(v1, v_none, "x", "x") == 10

#     with pytest.raises(ValueError, match="dimensions have to agree"):
#         Variable.check(v1, Variable("x", 5), "x", "x")


class TestName:
    """A Variable a user creates names a quantity; only the placeholder for
    "no variable" (`Variable.empty`) has no name."""

    def test_a_variable_needs_a_name(self):
        import pytest

        with pytest.raises(TypeError):
            Variable()  # type: ignore[call-arg]

    def test_no_name_is_refused_early(self):
        import pytest

        for name in (None, ""):
            with pytest.raises(ValueError, match="name"):
                Variable(name, dim=1)  # type: ignore[arg-type]

    def test_the_placeholder_has_no_name_and_is_empty(self):
        placeholder = Variable.empty()
        assert placeholder.name is None
        assert placeholder.is_empty

    def test_a_composite_is_named_after_its_parts(self):
        assert (Variable("x", 1) * Variable("t", 1)).name == "(x, t)"


class TestStructure:
    """is_composite, quantities and quantity: what a variable is made of."""

    def test_own_components_do_not_make_a_variable_composite(self):
        x = Variable("x", dim=2)
        assert [c.name for c in x.children] == ["x_1", "x_2"]
        assert not x.is_composite
        assert not Variable("t", dim=1).is_composite

    def test_a_product_is_composite_and_lists_its_quantities_in_order(self):
        x, t, s = Variable("x", dim=2), Variable("t", dim=1), Variable("s", dim=1)
        assert (x * t).is_composite
        assert (x * t).quantities == [x, t]
        assert (x * (t * s)).quantities == [x, t, s]
        assert x.quantities == [x]

    def test_a_component_is_its_own_quantity_and_part_of_its_variable(self):
        x = Variable("x", dim=2)
        assert x[0].quantities == [x[0]]
        assert x[0].quantity is x and x[1].quantity is x
        assert x.quantity is x

    def test_a_product_leaves_its_parts_unchanged(self):
        a, b = Variable("a", dim=1), Variable("b", dim=1)
        assert (a * b).children == [a, b]
        assert a.parent is None
        assert a.quantity is a


class TestValues:
    def test_the_shape_of_one_value_has_no_axis_for_a_scalar(self):
        assert Variable("u", dim=1).value_shape == ()
        assert Variable("v", dim=3).value_shape == (3,)
        assert Variable("A", dim=(2, 2)).value_shape == (2, 2)
        assert Variable("w").value_shape is None

    def test_a_value_is_read_as_floats_in_its_shape(self):
        assert Variable("t", dim=1).value_of(1) == 1.0
        assert Variable("x", dim=2).value_of([1, 0]) == (1.0, 0.0)
        assert Variable("A", dim=(2, 2)).value_of([[1, 0], [0, 1]]) == (
            (1.0, 0.0),
            (0.0, 1.0),
        )

    @pytest.mark.parametrize(
        "variable, value",
        [
            (Variable("x", dim=2), 1.0),
            (Variable("t", dim=1), (1.0,)),
            (Variable("A", dim=(2, 2)), [[1, 0], [0]]),
            (Variable("w"), 1.0),
        ],
    )
    def test_a_value_of_another_shape_is_refused(self, variable, value):
        with pytest.raises(ValueError):
            variable.value_of(value)

    @pytest.mark.parametrize("value", [True, "1", None])
    def test_a_value_is_made_of_numbers(self, value):
        with pytest.raises(TypeError):
            Variable("t", dim=1).value_of(value)


class TestTimeVariable:
    def test_time_is_a_one_dimensional_variable_named_t(self):
        t = TimeVariable()
        assert (t.name, t.dim) == ("t", 1)
        assert TimeVariable("tau").name == "tau"
