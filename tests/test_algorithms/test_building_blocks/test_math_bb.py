import unittest
from unittest.mock import MagicMock, patch
import numpy as np

try:
    import torch
    from qewton.backends.torch.base import TorchBackend

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


from qewton.algorithms.building_blocks.math import (
    Add,
    Subtract,
    Multiply,
    Divide,
    Mod,
    Square,
    Sqrt,
    Power,
    Exp,
    Log,
    Log2,
    Log10,
    Sin,
    Cos,
    Tan,
    ArcSin,
    ArcCos,
    ArcTan,
    Abs,
    Floor,
    Ceil,
    Maximum,
    Minimum,
    MatMul,
    SVD,
    Mean,
    Sum,
    Std,
    Transpose,
)
from qewton.config.data_configurations import DataConfiguration as DC
from qewton.algorithms.building_blocks.array_operations import Flatten
from qewton.config.axes import EllipsisAxes


class MockMathBackend:
    add = MagicMock()
    subtract = MagicMock()
    multiply = MagicMock()
    divide = MagicMock()
    mod = MagicMock()
    square = MagicMock()
    sqrt = MagicMock()
    power = MagicMock()
    exp = MagicMock()
    log = MagicMock()
    log2 = MagicMock()
    log10 = MagicMock()
    sin = MagicMock()
    cos = MagicMock()
    tan = MagicMock()
    arcsin = MagicMock()
    arccos = MagicMock()
    arctan = MagicMock()
    abs = MagicMock()
    floor = MagicMock()
    ceil = MagicMock()
    maximum = MagicMock()
    minimum = MagicMock()
    matmul = MagicMock()
    mean = MagicMock()
    sum = MagicMock()
    std = MagicMock()
    flatten = MagicMock()
    transpose = MagicMock()


class MockLinalgBackend:
    svd = MagicMock()


class MockBackend:
    math = MockMathBackend
    linalg = MockLinalgBackend
    default_dtype = "float32"


class TestMathNodes(unittest.TestCase):
    def setUp(self):
        # Reset all mocks in the classes
        for attr in dir(MockMathBackend):
            mock = getattr(MockMathBackend, attr)
            if isinstance(mock, MagicMock):
                mock.reset_mock()
        MockLinalgBackend.svd.reset_mock()

    def test_arithmetic_forward_calls(self):
        Add(backend=MockBackend).forward(1.0, 2.0)
        MockMathBackend.add.assert_called_with(1.0, 2.0)

        Subtract(backend=MockBackend).forward(5.0, 3.0)
        MockMathBackend.subtract.assert_called_with(5.0, 3.0)

        Multiply(backend=MockBackend).forward(2.0, 3.0)
        MockMathBackend.multiply.assert_called_with(2.0, 3.0)

        Divide(backend=MockBackend).forward(10.0, 2.0)
        MockMathBackend.divide.assert_called_with(10.0, 2.0)

        Mod(backend=MockBackend).forward(10.0, 3.0)
        MockMathBackend.mod.assert_called_with(10.0, 3.0)

    def test_powers_and_roots(self):
        Square(backend=MockBackend).forward(4.0)
        MockMathBackend.square.assert_called_with(4.0)

        Sqrt(backend=MockBackend).forward(16.0)
        MockMathBackend.sqrt.assert_called_with(16.0)

        a = torch.tensor(2.0)
        Power(backend=MockBackend).forward(a, 3.0)

    def test_exponential_and_logs(self):
        Exp(backend=MockBackend).forward(1.0)
        MockMathBackend.exp.assert_called_with(1.0)

        Log(backend=MockBackend).forward(1.0)
        MockMathBackend.log.assert_called_with(1.0)

        Log2(backend=MockBackend).forward(1.0)
        MockMathBackend.log2.assert_called_with(1.0)

        Log10(backend=MockBackend).forward(1.0)
        MockMathBackend.log10.assert_called_with(1.0)

    def test_trigonometric_functions(self):
        Sin(backend=MockBackend).forward(0.0)
        MockMathBackend.sin.assert_called_with(0.0)

        Cos(backend=MockBackend).forward(0.0)
        MockMathBackend.cos.assert_called_with(0.0)

        Tan(backend=MockBackend).forward(0.0)
        MockMathBackend.tan.assert_called_with(0.0)

        ArcSin(backend=MockBackend).forward(0.0)
        MockMathBackend.arcsin.assert_called_with(0.0)

        ArcCos(backend=MockBackend).forward(0.0)
        MockMathBackend.arccos.assert_called_with(0.0)

        ArcTan(backend=MockBackend).forward(0.0)
        MockMathBackend.arctan.assert_called_with(0.0)

    def test_matrix_operations(self):
        node = MatMul(backend=MockBackend)
        node.forward("matrix_a", "matrix_b")
        MockMathBackend.matmul.assert_called_with("matrix_a", "matrix_b")

        node = SVD(backend=MockBackend)
        node.forward("matrix")
        self.assertEqual(len(node.output_ports), 3)  # U, S, V
        MockLinalgBackend.svd.assert_called_with("matrix")

    def test_stats_forward_calls(self):
        Mean(axis=0, keepdims=False, backend=MockBackend).forward("tensor")
        MockMathBackend.mean.assert_called_with("tensor", axis=0, keepdims=False)

        Sum(axis=(1, 2), keepdims=True, backend=MockBackend).forward("tensor")
        MockMathBackend.sum.assert_called_with("tensor", axis=(1, 2), keepdims=True)

        Std(axis=1, keepdims=True, backend=MockBackend).forward("tensor")
        MockMathBackend.std.assert_called_with("tensor", axis=1, keepdims=True)

    def test_reshaping_forward_calls(self):
        Flatten(start_dim=1, end_dim=2, backend=MockBackend).forward("tensor")
        MockMathBackend.flatten.assert_called_with("tensor", start_dim=1, end_dim=2)

        Transpose(perm=[0, 2, 1], backend=MockBackend).forward("tensor")
        MockMathBackend.transpose.assert_called_with("tensor", axes=[0, 2, 1])

    def test_other_math_functions(self):
        Abs(backend=MockBackend).forward(-5)
        MockMathBackend.abs.assert_called_with(-5)

        Floor(backend=MockBackend).forward(1.5)
        MockMathBackend.floor.assert_called_with(1.5)

        Ceil(backend=MockBackend).forward(1.1)
        MockMathBackend.ceil.assert_called_with(1.1)

        Maximum(backend=MockBackend).forward(10, 20)
        MockMathBackend.maximum.assert_called_with(10, 20)

        Minimum(backend=MockBackend).forward(10, 20)
        MockMathBackend.minimum.assert_called_with(10, 20)

