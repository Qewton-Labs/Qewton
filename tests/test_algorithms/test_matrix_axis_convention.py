"""Test matrix of the axis convention (config README, "What a node computes
along its axes"): node × backend.

A node computes every element of its batch axes and ellipses on its own.
For every case and every batch or geometry dim of its inputs that lands
under a declared batch axes or ellipsis of the node and reappears at its
output (as matching follows it), the node computed on two halves along that
dim gives the node computed on the whole. Dims under a declared geometry or
feature axes may be mixed and are not split; dims the node drops (a
reduction) or changes (a slice along them) are not split either.

A node with `MIXES_BATCH` in its properties in the mode of the case
(`Node.properties_in`) mixes along its declared batch axes: there the halves
must differ.
"""

from __future__ import annotations

from typing import Annotated, Any

import numpy as np
import pytest
from backend_registry import DL_BACKEND_PARAMS

import qewton
from qewton.algorithms.building_blocks import activation_functions as af
from qewton.algorithms.building_blocks import array_operations as ao
from qewton.algorithms.building_blocks import channel_mlp, conv, embeddings, fno_block, linear, math, norms
from qewton.algorithms.building_blocks import skip_connections, spectral_convolution
from qewton.backends import use_backend
from qewton.config import dtypes as qd
from qewton.config.axes import AxesDim, BatchAxes, BroadcastDim, EllipsisDim, FeatureAxes, GeometryAxes
from qewton.config.data_configurations import DataConfiguration
from qewton.graphs.control_nodes.graph_node import FromFunctionNode
from qewton.graphs.graphs import Graph
from qewton.graphs.node_properties import NodeProperty
from qewton.graphs.nodes import EvaluationPhase, Node

#: Inputs as axes: ("B", n) a batch, ("F", shape) features, ("G", shape) a grid or points.
BF = [("B", 4), ("F", (3,))]
BFG = [("B", 4), ("F", (3,)), ("G", (8, 8))]
POINTS = [("G", (16,)), ("F", (2,))]


def _pinn_residual(backend):
    X, U = qewton.Variable("x", 2), qewton.Variable("u", 1)
    model = qewton.FCN(X, 8, U, 1, name="model", backend=backend)

    def residual(x):
        return model(x).laplacian(x) + 1.0

    return FromFunctionNode(residual, name="residual", backend=backend)


#: case -> (node factory, inputs, evaluation phase or None)
CASES = {
    "sin": (lambda b: math.Sin(backend=b), [BF], None),
    "add": (lambda b: math.Add(backend=b), [BF, BF], None),
    "add-broadcast": (lambda b: math.Add(backend=b), [BF, [("F", (3,))]], None),
    "matmul": (lambda b: math.MatMul(backend=b), [BF, [("F", (3, 2))]], None),
    "norm": (lambda b: math.Norm(backend=b), [BF], None),
    "inner": (lambda b: math.Inner(backend=b), [BF, BF], None),
    "dot": (lambda b: math.Dot(backend=b), [BF, BF], None),
    "transpose": (lambda b: math.Transpose([1, 0], backend=b), [BF], None),
    "mean-features": (lambda b: math.Mean(axis=1, backend=b), [BF], None),
    "std-features": (lambda b: math.Std(axis=1, backend=b), [BF], None),
    "mean-all": (lambda b: math.Mean(backend=b), [BF], None),
    "msn": (lambda b: norms.MSN(backend=b), [BF], None),
    "flatten-grid": (lambda b: ao.Flatten(1, backend=b), [BFG], None),
    "squeeze": (lambda b: ao.Squeeze(1, backend=b), [[("B", 4), ("F", (1,))]], None),
    "unsqueeze": (lambda b: ao.Unsqueeze(1, backend=b), [BF], None),
    "slice-features": (lambda b: ao.Slice((slice(None), slice(0, 2)), backend=b), [BF], None),
    "slice-batch": (lambda b: ao.Slice((slice(0, 2),), backend=b), [BF], None),
    "slice-last": (lambda b: ao.Slice((Ellipsis, 0), backend=b), [BF], None),
    "concat-features": (lambda b: ao.ConcatNode(1, backend=b), [BF, [("B", 4), ("F", (2,))]], None),
    "narrow-features": (lambda b: ao.Narrow(1, 0, 2, backend=b), [BF], None),
    "repeat-features": (lambda b: ao.Repeat(2, 1, backend=b), [BF], None),
    "reshape-features": (lambda b: ao.ReshapeAtDim(1, (2, 3), backend=b), [[("B", 4), ("F", (6,))]], None),
    "gelu": (lambda b: af.GELU(backend=b), [BFG], None),
    "linear": (lambda b: linear.Linear(3, 5, backend=b), [BF], None),
    "fcn-points": (lambda b: qewton.FCN(2, 8, 1, 2, backend=b), [POINTS], None),
    "fcn-batch-points": (lambda b: qewton.FCN(2, 8, 1, 2, backend=b), [[("B", 4), ("G", (16,)), ("F", (2,))]], None),
    "qres": (lambda b: qewton.QRES(2, 8, 1, 2, backend=b), [POINTS], None),
    "harmonic-fcn": (lambda b: qewton.HarmonicFCN(2, 8, 1, 2, max_harmonic=3, backend=b), [POINTS], None),
    "pinn-residual": (_pinn_residual, [POINTS], None),
    "conv2d": (lambda b: conv.Conv2D(3, 5, 3, backend=b), [BFG], None),
    "conv2d-padded": (lambda b: conv.Conv2D(3, 5, 3, padding=1, backend=b), [BFG], None),
    "flattened-1x1-conv": (lambda b: conv.Flattened1dConv(3, 5, 1, backend=b), [BFG], None),
    "max-pool": (lambda b: conv.MaxPool2D(2, backend=b), [BFG], None),
    "avg-pool": (lambda b: conv.AvgPool2D(2, backend=b), [BFG], None),
    "interpolate": (lambda b: conv.Interpolate(size=(4, 4), backend=b), [BFG], None),
    "batch-norm-train": (lambda b: conv.BatchNorm2D(3, backend=b), [BFG], EvaluationPhase.TRAIN),
    "batch-norm-eval": (lambda b: conv.BatchNorm2D(3, backend=b), [BFG], EvaluationPhase.VALIDATION),
    "grid-embedding": (lambda b: embeddings.GridEmbeddingND(2, 2, backend=b), [[("B", 4), ("F", (2,)), ("G", (8, 8))]],
                       None),
    "soft-gating": (lambda b: skip_connections.SoftGating(3, bias=True, backend=b), [BFG], None),
    "spectral-conv": (lambda b: spectral_convolution.SpectralConv(3, 5, (4, 4), backend=b), [BFG], None),
    "channel-mlp": (lambda b: channel_mlp.ChannelMLP(3, 5, 4, backend=b), [BFG], None),
    "fno-block": (lambda b: fno_block.FNOBlock(3, 3, (4, 4), backend=b), [BFG], None),
    "fno": (lambda b: qewton.FNO(n_modes=(4, 4), in_channels=3, out_channels=1, hidden_channels=8, n_layers=2,
                                 backend=b), [BFG], None),
    "cnn": (lambda b: qewton.CNN(in_channels=3, hidden_channels=8, out_channels=3, n_hidden_layers=2,
                                 kernel_size=(3, 3), backend=b), [BFG], None),
}

#: Cases without a dim to split, and why.
NOTHING_SPLIT = {
    "mean-all": "reduces every dim",
    "msn": "reduces every dim",
    "slice-batch": "slices along the batch",
    "matmul": "its declaration (an ellipsis inside its features) does not fix where the batch lies",
}


class _Source(Node):
    """Outputs a fixed tensor with the given axes."""

    def __init__(self, axes, value, backend):
        self.axes, self.value = axes, value
        super().__init__("source", backend=backend)

    def config(self) -> DataConfiguration:
        return DataConfiguration(*self.axes, dtype=qd.Float32)

    def forward(self) -> Annotated[Any, _Source.config]:
        return self.value


def _axes(spec, shared):
    """The axes of one input; equal entries of the inputs of a case are one
    object, as the outputs of one data loader share their axes."""
    make = {"B": lambda n: BatchAxes(AxesDim(n)), "F": lambda s: FeatureAxes(shape=s),
            "G": lambda s: GeometryAxes(shape=tuple(AxesDim(n) for n in s))}
    return [shared.setdefault(item, make[item[0]](item[1])) for item in spec]


def _shape(spec):
    return tuple(n for kind, size in spec for n in ([size] if kind == "B" else size))


def _kinds(spec):
    return [kind for kind, size in spec for _ in ([size] if kind == "B" else size)]


def _dims(config):
    matching = config.matching
    return [dim for axes in matching.expand(config.axes) for dim in matching.expand(axes.shape)]


def _carries(config, dim) -> bool:
    """Whether `dim` of the matching of `config` is the same dim as `dim`, or
    broadcasts it with a dim of size 1 or with itself."""
    matching = config.matching

    def carried(item):
        if matching.representative(item) is matching.representative(dim):
            return True
        if isinstance(item, BroadcastDim):
            first, second = item.dim_1, item.dim_2
            return any(carried(x) and (matching.size(y) == 1 or carried(y))
                       for x, y in ((first, second), (second, first)))
        return False

    return [carried(item) for item in _dims(config)]


def _declared_kinds(declaration, ndim):
    """The kind of declared axes at every axis of an input of `ndim` axes;
    None where the declaration does not fix it."""
    sizes = [None if any(isinstance(d, EllipsisDim) for d in a.shape) or a.is_ellipsis else len(a.shape)
             for a in declaration.axes]
    if sizes.count(None) > 1:
        return [None] * ndim
    free = ndim - sum(size for size in sizes if size is not None)
    kinds = []
    for axes, size in zip(declaration.axes, sizes):
        kinds += [type(axes).__name__] * (free if size is None else size)
    return kinds if len(kinds) == ndim else [None] * ndim


def _run(node, tensors):
    out = node(*tensors)
    return out if isinstance(out, tuple) else (out,)


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
@pytest.mark.parametrize("case", list(CASES))
def test_elements_under_batch_axes_and_ellipses_are_computed_on_their_own(backend, case):
    factory, specs, phase = CASES[case]
    rng = np.random.default_rng(0)
    shared: dict = {}
    with use_backend(backend):
        node = factory(backend)
        arrays = [rng.normal(size=_shape(spec)).astype(np.float32) for spec in specs]
        sources = [_Source(_axes(spec, shared), backend.build_tensor(a, dtype=qd.Float32), backend)
                   for spec, a in zip(specs, arrays)]
        graph = Graph()
        for source, port in zip(sources, node.input_ports):
            graph.connect(source.output_ports[0], port)
        graph.setup()
        if phase is not None:
            node.set_mode(phase)
        mixes_batch = NodeProperty.MIXES_BATCH in node.properties_in(phase or EvaluationPhase.PREDICT)
        whole = [np.asarray(backend.to_numpy(v)) for v in _run(node, [s.value for s in sources])]
        source_configs = [graph.config_of(s.output_ports[0]) for s in sources]
        output_configs = [graph.config_of(p) for p in node.output_ports]
        input_kinds = [_declared_kinds(port.data_configuration, a.ndim) for port, a in zip(node.input_ports, arrays)]
        checked = set()
        for i, spec in enumerate(specs):
            for axis, kind in enumerate(_kinds(spec)):
                dim = _dims(source_configs[i])[axis]
                if kind == "F" or any(_carries(c, dim)[axis] for c in source_configs[:i]):
                    continue
                at = [(j, _carries(c, dim).index(True)) for j, c in enumerate(source_configs) if any(_carries(c, dim))]
                if any(input_kinds[j][k] not in ("BatchAxes", "EllipsisAxes") for j, k in at):
                    continue  # the node may mix along it
                out_at = [(o, _carries(c, dim).index(True)) for o, c in enumerate(output_configs) if any(_carries(c, dim))]
                if len(out_at) != len(output_configs):
                    continue  # dropped or changed: a reduction or an index along it
                halves = []
                for half in (0, 1):
                    parts = list(arrays)
                    for j, k in at:
                        n = arrays[j].shape[k]
                        parts[j] = np.take(arrays[j], range(0, n // 2) if half == 0 else range(n // 2, n), axis=k)
                    halves.append(_run(node, [backend.build_tensor(np.ascontiguousarray(p), dtype=qd.Float32)
                                              for p in parts]))
                joined = [np.concatenate([np.asarray(backend.to_numpy(h[o])) for h in halves], axis=k)
                          for o, k in out_at]
                same = all(j.shape == w.shape and np.allclose(j, w, rtol=1e-4, atol=1e-5)
                           for j, w in zip(joined, whole))
                mixes = mixes_batch and all(input_kinds[j][k] == "BatchAxes" for j, k in at)
                assert same == (not mixes), f"{case}: split along {kind} input {i} axis {axis}"
                checked.add(kind)
    assert bool(checked) == (case not in NOTHING_SPLIT), f"{case}: split {checked or 'nothing'}"
