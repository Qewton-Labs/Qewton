from __future__ import annotations

from numbers import Real

from qewton.config.saving.saving import Serializable


class Variable(Serializable):
    """A named quantity or coordinate, e.g. the output u of a function or the
    space coordinate x, compared by name and dim; the order of children matters.

    A variable with an integer dim above 1 gets its own components as children
    (x_1, x_2 for x). A product such as `x * t` is a composite variable whose
    children are the variables it is made of.

    Args:
        name: The name.
        dim: The number of components, a tuple for values with several axes (a
            matrix), or None if unknown.
        children: The variables it is composed of, if it is a composite.
        parent: The variable it is part of.

    Attributes:
        name (str or None): The name.
        dim (int, tuple of int or None): The number of components, or the
            shape of a value with several axes.
        children (list of Variable): Its own components, or the variables it is
            composed of.
        parent (Variable or None): The variable it is part of; a variable's
            first product also becomes its parent.
        is_composite (bool): Whether it is composed of other variables, as x * t
            is; its own components do not make it composite.
        quantities (list of Variable): The distinct quantities it bundles, in
            order: [u, p] for u * p, [x] for x and [x_1] for its component x_1.
        quantity (Variable): The quantity it is part of: x for its component
            x_1, else itself.
        value_shape (tuple of int or None): The shape of one value: () for dim
            1, (n,) for dim n, the dim for a tuple; None for an unknown dim.
            Unlike `shape`, a scalar has no axis.
    """

    def __deepcopy__(self, memo):
        # Variables are objects with reference identity, not names (the
        # same principle that makes Scale an object rather than a string
        # key) - two ports/configs are "the same quantity" exactly when
        # they share one Variable instance. Every node's dynamic
        # DataConfiguration is a deepcopy of its static one
        # (Node.copy_data_config_of_port), so without this, a caller who
        # deliberately passes the same Variable to two different nodes
        # would still see two different (deep-copied) objects looking back
        # from each node's own dynamic config - silently defeating any
        # identity-based comparison. Exempted from copying instead, the
        # same way SampledGeometry.__deepcopy__ already exempts itself for
        # an analogous reason.
        return self

    def __init__(
        self,
        name: str | None = None,
        dim: int | tuple[int, ...] | None = None,
        children: list[Variable] | None = None,
        parent: Variable | None = None,
    ):
        self.name = name
        self.parent = parent

        if children is None:
            if isinstance(dim, int):
                if dim == 1 or dim == 0:
                    self.children = []
                else:
                    self.children = [
                        Variable(Variable._component_name(name, i), dim=1, parent=self)
                        for i in range(dim)
                    ]
                self.dim = dim
            if isinstance(dim, tuple):
                assert (
                    children is None
                ), "Variables with multiple axes cannot have children."
                self.dim = dim
                self.children = []

        if children is not None:
            self.children = children
            overall_dim = 0
            c_dim_is_none = False
            for child in children:
                if child.parent is None:
                    child.parent = self
                if isinstance(child.dim, tuple):
                    raise ValueError("Children cannot have multiple axes.")
                if isinstance(child.dim, int):
                    overall_dim += child.dim
                elif child.dim is None:
                    c_dim_is_none = True

            if c_dim_is_none:
                if dim is None:
                    self.dim = None
                else:
                    raise ValueError("Cannot specify dim from parent to children.")
            else:
                self.dim = overall_dim
                if dim is not None:
                    assert (
                        dim == overall_dim
                    ), f"Computed dim {self.dim} does not agree with given dim {dim}"

        else:
            if dim is None:
                self.dim = dim
                self.children = []

    @classmethod
    def empty(cls):
        return cls()

    @staticmethod
    def _component_name(name: str | None, index: int) -> str:
        """The name of the own component `index` (from 0) of a variable `name`:
        x_1, x_2, ... The constructor names components this way, and
        `is_composite` recognizes them by it."""
        return f"{name}_{index + 1}"

    @property
    def is_composite(self) -> bool:
        if self.is_leaf:
            return False
        own = [Variable._component_name(self.name, i) for i in range(len(self.children))]
        return [child.name for child in self.children] != own

    @property
    def is_leaf(self):
        return len(self.children) == 0

    @property
    def leaves(self):
        if self.is_leaf:
            return [self]
        else:
            leaves = []
            for child in self.children:
                leaves.extend(child.leaves)
            return leaves

    @property
    def quantities(self) -> list[Variable]:
        if not self.is_composite:
            return [self]
        return [q for child in self.children for q in child.quantities]

    @property
    def quantity(self) -> Variable:
        parent = self.parent
        if (
            parent is not None
            and not parent.is_composite
            and any(child is self for child in parent.children)
        ):
            return parent.quantity
        return self

    @property
    def value_shape(self) -> tuple[int, ...] | None:
        if self.dim is None:
            return None
        if isinstance(self.dim, tuple):
            return self.dim
        return () if self.dim == 1 else (self.dim,)

    def value_of(self, value: object) -> float | tuple:
        """A value of this variable as Python floats, e.g. the position of a slice
        of a coordinate or an offset along it.

        Args:
            value: A number for a variable of dim 1, else (nested) lists or tuples
                of numbers in the shape `value_shape`; Python or numpy numbers.

        Returns:
            float or tuple: The value, as nested tuples of floats.

        Raises:
            TypeError: For a value that is not made of numbers.
            ValueError: For a value of another shape, or a variable without dim.
        """
        if self.value_shape is None:
            raise ValueError(f"{self.name!r} has no dim, so its values have no shape.")
        numbers, shape = nested_numbers(value)
        if shape != self.value_shape:
            expected = self.value_shape
            needed = f"shape {expected}" if expected else "a number"
            raise ValueError(f"A value of {self.name!r} needs {needed}, got {value!r}.")
        return numbers

    @property
    def leaf_names(self) -> set[str]:
        """The names of every leaf in this Variable's tree."""
        return {leaf.name for leaf in self.leaves}

    @property
    def math_name(self) -> str:
        """`.name`, wrapped for TeX math-mode rendering (Plotly's MathJax
        support) - every Variable is a plotted quantity, so every Variable
        renders as a math symbol wherever a name is shown as a title/label.
        The single place this wrapping is defined, so callers throughout
        visualization (e.g. the titles in ``qewton.visualization.references``)
        stay consistent by deferring to it instead of re-wrapping their own
        `$...$` in different places.

        Anything that ends up named but isn't actually a Variable - a plain
        Axes, or a TablePlot column key - is deliberately not a Variable in
        the first place and has no equivalent here; it renders as plain
        text unless the caller wraps it themselves.
        """
        return f"${self.name}$"

    def __getitem__(self, key):
        if isinstance(key, int):
            return self.leaves[key]
        if isinstance(key, str):
            for child in self.children:
                if child.name == key:
                    return child
            raise KeyError(f"No child with name {key}")
        raise TypeError(f"A variable is indexed by int or str, got {key!r}.")

    def __iter__(self):
        return iter(self.leaves)

    def __repr__(self):
        if self.is_leaf:
            return f"Variable({self.name}, dim={self.dim})"
        return f"Variable({self.name}, dim={self.dim}, children={len(self.children)})"

    def __mul__(self, other: Variable) -> "Variable":
        if not isinstance(other, Variable):
            # Not a composition: let the other operand handle it, e.g. t * u.
            return NotImplemented
        new_var = Variable(name=f"({self.name}, {other.name})", children=[self, other])
        if self.parent is None:
            self.parent = new_var
        if other.parent is None:
            other.parent = new_var
        return new_var

    __add__ = __mul__

    @staticmethod
    def compose(variables: list[Variable]) -> Variable:
        """Folds `variables` into one Variable via `*`, left to right.

        Returns the single variable itself, unchanged, when only one is
        given - `*`-ing a lone variable would otherwise wrap it in a
        pointless composite.
        """
        if len(variables) == 1:
            return variables[0]
        result = variables[0]
        for variable in variables[1:]:
            result = result * variable
        return result

    @classmethod
    def from_dict(cls, data: dict[str, int | tuple[int, ...]]) -> Variable:
        children = []
        name = "("
        if len(data) == 0:
            return cls()
        for k, v in data.items():
            if isinstance(v, (int, tuple)):
                children.append(Variable(name=k, dim=v))
                name += f"{k}, "
            else:
                raise ValueError(f"Invalid value type for key {k}: {type(v)}")
        if len(children) == 1:
            return children[0]
        return cls(name=name.rstrip(", ") + ")", children=children)

    def get_slice(self, variable: Variable) -> slice:
        """Computes a slice index for the variable provided in this main
        variable. The provided variable has to be included in this
        variable

        Args:
            variable (Variable): The variable for which to compute the slice.

        Raises:
            KeyError: If the provided variable contains keys that are not present
                in this variable.

        Returns:
            tuple[slice, ...] | list[int]: The slice indices.
        """
        if variable == self:
            return slice(None)
        if self.is_leaf:
            raise KeyError(f"Variable '{variable.name}' not found in '{self.name}'")
        running_idx = 0
        for child in self.children:
            if variable == child:
                return slice(running_idx, running_idx + child.dim)  # type: ignore
            if variable in child:
                child_slice = child.get_slice(variable)
                return slice(
                    running_idx + child_slice.start, running_idx + child_slice.stop
                )
            running_idx += child.dim  # type: ignore
        raise KeyError(f"Variable '{variable.name}' not found in '{self.name}'")

    @property
    def is_empty(self) -> bool:
        """Check if the variable has no children and dim is 0.

        Returns:
            bool: True if the variable is empty, False otherwise.
        """
        return self.dim is None and len(self.children) == 0 and self.name is None

    def _hash_name(self):
        hash_name = self.name if self.name is not None else ""
        hash_name += str(self.dim)
        for v in self.children:
            hash_name += v._hash_name()  # pylint: disable=W0212
            hash_name += ";"
        return hash_name

    def __hash__(self):
        return hash(self._hash_name())

    def __eq__(self, other):
        if not isinstance(other, Variable):
            return False
        return self._hash_name() == other._hash_name()

    def prune(self, keep_names: set[str]) -> "Variable | None":
        """Removes every leaf whose name isn't in `keep_names`, preserving
        as much of the original grouping as possible.

        Returns this Variable itself, unchanged, if none of its leaves
        needed dropping - so an auto-expanded multi-component variable used
        whole stays whole instead of being flattened into its individual
        components just because some other, unrelated variable needed
        pruning. Returns None if every leaf was dropped.
        """
        if self.is_leaf:
            return self if self.name in keep_names else None
        survivors = [child.prune(keep_names) for child in self.children]
        survivors = [child for child in survivors if child is not None]
        if survivors == self.children:
            return self
        if not survivors:
            return None
        return Variable.compose(survivors)

    def unify(self, other: Variable) -> Variable:
        """Unifies two variables, i.e. checks if they are compatible and returns
        a new variable containing the information from both original variables.

        Args:
            other (Variable): The other variable to unify with.

        Raises:
            ValueError: If the variables have multiple axes.
            ValueError: If the variable names do not agree for unification.
        """
        if self.is_empty:
            return other
        if other.is_empty:
            return self
        if isinstance(self.dim, tuple) or isinstance(other.dim, tuple):
            raise ValueError("Can not combine variables with multiple axes.")

        # check name
        if self.name is None:
            out_name = other.name
        elif other.name is None:
            out_name = self.name
        elif self.name != other.name:
            raise ValueError("Variable names have to agree for unification.")
        else:
            out_name = self.name

        # check dim
        if self.dim is None:
            out_dim = other.dim
        elif other.dim is None:
            out_dim = self.dim
        elif self.dim != other.dim:
            raise ValueError("Variable dimensions have to agree for unification.")
        else:
            out_dim = self.dim

        # check children
        out_children = []
        for child1, child2 in zip(self.children, other.children):
            out_children.append(child1.unify(child2))

        return Variable(out_name, out_dim, out_children)

    @property
    def shape(self):
        if isinstance(self.dim, tuple):
            return self.dim
        return (self.dim,)

    def __contains__(self, other: Variable):
        if self.is_empty:
            return False
        if other == self:
            return True
        for child in self.children:
            if other in child:
                return True
        return False


class TimeVariable(Variable):
    """The time coordinate: the one-dimensional coordinate along which things
    evolve, named "t" by default.

    Wherever its meaning matters, a TimeVariable says which coordinate is time,
    e.g. the order in time of an equation or the axis to animate. A time-like
    coordinate that is not the evolution direction, such as the variable of a
    memory integral, is a plain `Variable`.

    Args:
        name: The name.
    """

    def __init__(self, name: str = "t"):
        super().__init__(name, dim=1)


def nested_numbers(value: object) -> tuple[float | tuple, tuple[int, ...]]:
    """A number, vector or matrix as nested tuples of floats, with its shape: () for
    a number, (n,) for a vector, (n, m) for a matrix.

    Args:
        value: A Python or numpy number, or (nested) lists or tuples of them.

    Returns:
        tuple: The nested tuples of floats, then the shape.

    Raises:
        TypeError: For a value that is not made of numbers; a bool is no number.
        ValueError: For a ragged nesting.
    """
    if isinstance(value, (list, tuple)):
        found = [nested_numbers(item) for item in value]
        shapes = {shape for _, shape in found}
        if len(shapes) > 1:
            raise ValueError(f"Expected a rectangular nesting of numbers, got {value!r}.")
        inner = shapes.pop() if shapes else ()
        return tuple(numbers for numbers, _ in found), (len(found), *inner)
    if isinstance(value, Real) and not isinstance(value, bool):
        return float(value), ()
    raise TypeError(f"Expected numbers in (nested) lists or tuples, got {value!r}.")
