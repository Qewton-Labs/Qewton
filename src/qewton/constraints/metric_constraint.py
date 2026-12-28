from collections.abc import Collection

from qewton.constraints.base import Constraint, ConstraintObjective
from qewton.config.data_configurations import DataConfiguration, DynamicDataConfiguration
from qewton.config.errors import StructureUnknown
from qewton.constraints.weight_functions import ConstraintWeightFunction
from qewton.optim.parameters.categorical_hyperparameter import (
    HyperParameter,
    BooleanHyperparameter,
)
from qewton.optim.parameters.number_hyperparameter import ContinuousHyperparameter
from qewton.graphs.nodes import InputPort, NodeState
from qewton.graphs.graphs import Graph
from qewton.graphs.control_nodes.graph_node import GraphNode
from qewton.algorithms.building_blocks.math import (
    Subtract,
    Square,
    Mean,
    Divide,
    Sum,
    Add,
)
from qewton.optim.base import ALWAYS, EvaluationPhase
from qewton.backends.selection import backend_or_in_use


class MetricConstraint(Constraint):
    """A metric constraint is a constraint that computes a metric
    between two inputs, e.g. the MSE between the output of the model
    and some target data. The metric can be computed in a relative way,
    i.e. the MSE is divided by the variance of the target data,
    to make it scale invariant.

    Args:
        input_config (DataConfiguration, optional): The expected data of the
            first input (the prediction). Defaults to DataConfiguration.empty().
        target_config (DataConfiguration, optional): The expected data of the
            second input (the target), which may also be a Python number.
            Defaults to DataConfiguration.empty().
        name (str, optional): A name of the constraint.
            Defaults to "MetricConstraint".
        relative (bool | BooleanHyperparameter, optional): If a relative loss
            should be computed. Defaults to False.
        epsilon (_type_, optional): A small tolerance added to the relative
            loss to avoid dividing by zero. Defaults to 1e-8.
    """

    def __init__(
        self,
        input_config: DataConfiguration = DataConfiguration.empty(),
        target_config: DataConfiguration = DataConfiguration.empty(),
        name="MetricConstraint",
        relative: bool | BooleanHyperparameter = False,
        evaluated_in_mode: EvaluationPhase | Collection[EvaluationPhase] = ALWAYS,
        weight: float | ContinuousHyperparameter = 1,
        backend=None,
        epsilon=1e-6,
        **kwargs,
    ):
        backend = backend_or_in_use(backend)
        super().__init__(
            name=name,
            weight=weight,
            backend=backend,
            objective=ConstraintObjective.MINIMIZE,
            evaluated_in_mode=evaluated_in_mode,
            **kwargs,
        )
        self.relative = HyperParameter.from_value(relative, "Relative Constraint")
        self.epsilon = epsilon  # for computation of the relative loss.

        if len(self._input_ports) == 0:
            self._build_input_ports(input_config, target_config)

    def _build_input_ports(
        self, input_config: DataConfiguration, target_config: DataConfiguration
    ):
        if not hasattr(self, "_input_ports"):
            self.input_1 = InputPort(input_config, self, name="input1")
            self.input_2 = InputPort(target_config, self, name="input2")
            self._input_ports = [self.input_1, self.input_2]

    def relate(
        self, prediction: DynamicDataConfiguration, target: DynamicDataConfiguration
    ) -> None:
        """A target with dims has the configuration of the prediction: the
        same dims and Variables. A target without dims, e.g. the ``0.0`` in
        ``constraint(residual, 0.0)``, is compared with every value."""
        if any(axes.is_ellipsis for axes in target.axes):
            raise StructureUnknown(f"The target {target} is not known yet.")
        if target.axes:
            prediction.merge(target)

    @property
    def hyperparameters(self) -> list[HyperParameter]:
        return super().hyperparameters + [self.relative]


class MSEConstraint(MetricConstraint, GraphNode):
    """A constraint that computes the mean squared error between two inputs"""

    # TODO: Add different kind of norms

    def __init__(
        self,
        name="MSEConstraint",
        relative: bool | BooleanHyperparameter = False,
        evaluated_in_mode: EvaluationPhase | Collection[EvaluationPhase] = ALWAYS,
        weight: float | ContinuousHyperparameter = 1,
        activation_condition: ConstraintWeightFunction | None = None,
        backend=None,
        epsilon=1e-8,
    ):
        backend = backend_or_in_use(backend)
        self.subtract_node = Subtract(backend=backend)
        self.sum_node = Sum(backend=backend, axis=-1)
        self.square_node = Square(backend=backend)

        self.sum_node_relative = Sum(backend=backend, axis=-1)
        self.square_node_relative = Square(backend=backend)
        self.divide_node = Divide(backend=backend)
        self.eps_add_node = Add(backend=backend)
        self.eps_add_node.input_ports[1].default = epsilon

        self.mean_node = Mean(backend=backend)

        new_graph, in_ports, out_ports = self._build_graph(
            relative.value if isinstance(relative, BooleanHyperparameter) else relative
        )

        super().__init__(
            graph=new_graph,
            weight=weight,
            activation_condition=activation_condition,
            relative=relative,
            input_ports=in_ports,
            output_ports=out_ports,
            name=name,
            backend=backend,
            epsilon=epsilon,
            evaluated_in_mode=evaluated_in_mode,
        )
        self.set_state(NodeState.UNINITIALIZED)

        self._graph.setup(plan=False)

    def _build_graph(self, use_relative: bool):
        new_graph = Graph()
        new_graph.connect(self.subtract_node, self.square_node)
        new_graph.connect(self.square_node, self.sum_node)
        if use_relative:
            new_graph.connect(self.square_node_relative, self.sum_node_relative)
            new_graph.connect(self.sum_node_relative, self.eps_add_node.input_ports[0])
            new_graph.connect(self.eps_add_node, self.divide_node.input_ports[1])
            new_graph.connect(self.sum_node, self.divide_node.input_ports[0])
            new_graph.connect(self.divide_node, self.mean_node)
        else:
            new_graph.connect(self.sum_node, self.mean_node)

        self._build_input_ports(
            self.subtract_node.input_ports[0].data_configuration,
            self.subtract_node.input_ports[1].data_configuration,
        )

        in_ports = {
            self.input_1: [self.subtract_node.input_ports[0]],
            self.input_2: [self.subtract_node.input_ports[1]],
        }
        if use_relative:
            in_ports[self.input_2].append(self.square_node_relative.input_ports[0])

        return new_graph, in_ports, self.mean_node.output_ports

    def build(self):
        new_graph, in_ports, out_ports = self._build_graph(self.relative.value)
        self.setup_graph(new_graph, input_ports=in_ports, output_ports=out_ports)
