"""How backends implement protocols: complete parts, `Unsupported`
declarations and dtype tables."""

from __future__ import annotations

import numpy as np
import pytest
from backend_registry import BACKEND_PARAMS

from qewton.backends.dtype_table import DTypeTable
from qewton.backends.linalg import LinAlgBackend
from qewton.backends.unsupported import Unsupported
from qewton.config import dtypes as qd


def test_a_part_must_implement_or_declare_every_op():
    with pytest.raises(TypeError, match="det, inv"):

        class Incomplete(LinAlgBackend):
            svd = staticmethod(np.linalg.svd)
            pca = Unsupported()
            norm = staticmethod(np.linalg.norm)


def test_an_unsupported_op_raises_and_is_listed():
    class Partial(LinAlgBackend):
        svd = staticmethod(np.linalg.svd)
        pca = Unsupported()
        norm = staticmethod(np.linalg.norm)
        det = staticmethod(np.linalg.det)
        inv = Unsupported()

    assert Partial.unsupported_ops() == {"pca", "inv"}
    with pytest.raises(ValueError, match="Partial does not support 'inv'"):
        Partial.inv(np.eye(2))


@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_a_backend_lists_the_unsupported_ops_of_its_parts(backend):
    for name in backend.unsupported_ops():
        part, op = name.split(".")
        assert op in backend.parts()[part].unsupported_ops()


TABLE = DTypeTable("Library", {qd.Float32: np.float32, qd.Int64: np.int64})


@pytest.mark.parametrize(
    "dtype, expected",
    [(qd.Float32, np.float32), (None, None), (qd.Number, None), (np.float32, np.float32)],
    ids=["element dtype", "None", "Number", "library type"],
)
def test_a_dtype_table_translates_to_the_library(dtype, expected):
    assert TABLE.native(dtype) is expected


@pytest.mark.parametrize(
    "dtype, message",
    [(qd.Float64, "Library does not support the dtype Float64"), (bool, "neither a Qewton dtype")],
    ids=["unsupported element dtype", "no dtype"],
)
def test_a_dtype_table_rejects(dtype, message):
    with pytest.raises(ValueError, match=message):
        TABLE.native(dtype)


def test_a_dtype_table_reads_back_the_element_dtype():
    assert TABLE.qewton(np.dtype(np.int64)) is qd.Int64
    with pytest.raises(ValueError, match="no Qewton dtype"):
        TABLE.qewton(np.dtype(np.float64))


def test_a_dtype_table_accepts_only_element_dtypes():
    with pytest.raises(ValueError, match="no element dtypes"):
        DTypeTable("Library", {qd.Number: np.float32})
