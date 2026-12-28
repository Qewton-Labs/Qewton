from collections.abc import Iterable
from typing import Any
from itertools import product
import warnings
import random
import math

from qewton.optim.names import unique_names
from qewton.optim.parameters.hyperparameter_base import HyperParameter, hyperparameters_in


class HyperParameterDAG:
    """A directed acyclic graph (DAG) representing HyperParameter dependencies.

    Args:
        hyperparameters (Iterable[HyperParameter]): The hyperparameters; those
            they depend on (`active_when`) are added.

    Attributes:
        sorted_nodes (list[HyperParameter]): The hyperparameters, each after
            those it depends on, else in the given order.
        names (dict[str, HyperParameter]): The hyperparameters by a name of
            their own, in the order of `sorted_nodes`: their name, with an
            index if several have it (``"Learning Rate"``,
            ``"Learning Rate_2"``). Results show them under it, and it tells
            them apart in another process, where they are copies.
    """

    def __init__(self, hyperparameters: Iterable[HyperParameter]):
        self.graph = self.build_graph(hyperparameters)
        self.sort()
        self.names = dict(
            zip(unique_names(hp.name for hp in self.sorted_nodes), self.sorted_nodes)
        )

    def build_graph(
        self, hyperparameters: Iterable[HyperParameter]
    ) -> dict[HyperParameter, set[HyperParameter]]:
        """The hyperparameters depending on each one."""
        graph: dict[HyperParameter, set[HyperParameter]] = {hp: set() for hp in hyperparameters}
        for hp in list(graph):
            for dep in hyperparameters_in(d.sources for d in hp.dependencies):
                # Edge from parameter to parameters that depend on it
                graph.setdefault(dep, set()).add(hp)
        return graph

    def sort(self):
        in_degree = {node: 0 for node in self.graph}
        for deps in self.graph.values():
            for dep in deps:
                in_degree[dep] += 1

        self.sorted_nodes: list[HyperParameter] = []
        while ready := [node for node, degree in in_degree.items() if degree == 0]:
            node = ready[0]
            del in_degree[node]
            self.sorted_nodes.append(node)
            for dep in self.graph[node]:
                in_degree[dep] -= 1

        # Nodes that depend on each other are never ready:
        if in_degree:
            raise ValueError("Cycle detected in hyperparameter dependencies!")

    def named(self, values: dict[HyperParameter, Any]) -> dict[str, Any]:
        """The `values` of a trial by the names of the hyperparameters
        (`names`)."""
        return {name: values[hp] for name, hp in self.names.items() if hp in values}

    def create_random_samples(self, n_samples: int) -> list[dict[HyperParameter, Any]]:
        random_samples = []
        for _ in range(n_samples):
            random_sample = {}
            for node in self.sorted_nodes:
                if node.is_active(random_sample):
                    random_sample[node] = node.sample_parameter_random()
            random_samples.append(random_sample)
        return random_samples

    def _index_to_combo(self, index: int, hp_grids: list[list]) -> tuple:
        """Decode a flat index into the combination a mesh grid
        would have produced at that position, without materializing the
        whole product."""
        combo = []
        for grid in reversed(hp_grids):
            index, r = divmod(index, len(grid))
            combo.append(grid[r])
        return tuple(reversed(combo))

    def create_grid_samples(self, n_samples: int) -> list[dict[HyperParameter, Any]]:
        hp_grids = [hp.tuning_grid for hp in self.sorted_nodes]

        total_size = math.prod(len(g) for g in hp_grids) if hp_grids else 0

        if total_size > n_samples:
            # Sample n_samples unique indices from the product space,
            # then decode only those, never build the full product.
            sampled_indices = random.sample(range(total_size), n_samples)
            total_param_grid = [
                self._index_to_combo(i, hp_grids) for i in sampled_indices
            ]
        else:
            # We need all combinations anyway, so materializing is fine (and unavoidable).
            total_param_grid = list(product(*hp_grids))
            if len(total_param_grid) < n_samples:
                warnings.warn(
                    f"Defined tuning grids in given HyperParameters only yield "
                    f"{len(total_param_grid)} combinations. To sample {n_samples} "
                    f"combinations, increase the 'default_grid' in the HyperParameters."
                )

        grid_samples = []
        for current_params in total_param_grid:
            config = {}
            for hp, value in zip(self.sorted_nodes, current_params):
                if hp.is_active(config):
                    config[hp] = value
            grid_samples.append(config)
        return grid_samples
