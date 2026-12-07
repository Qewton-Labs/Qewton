"""Measures on the values of samples, run by a data analysis on request.

`DataAnalysis` says how many samples to draw and which measures to run; pass it to
`Fingerprint.of(task, analysis=...)` or `recommend(task, analysis=...)`. A measure is
a `Measure` subclass; defining one registers it. The built-in measures are in
`methods/`, one module each.
"""

from qewton.fingerprint.measures.analysis import AnalysisSummary, DataAnalysis
from qewton.fingerprint.measures.compute import (
    Calculator,
    GaussianKernel,
    Kernel,
    KernelRidge,
    LinearKernel,
)
from qewton.fingerprint.measures.measure import Measure
from qewton.fingerprint.measures.values import SampledFunction, SampledValues, Side

# The built-in measures, registered in this order.
from qewton.fingerprint.measures.methods import (
    AxisSpectrum,
    CorrelationLength,
    Correlogram,
    FourierSpectrum,
    GridSpectra,
    IntrinsicDimension,
    LearningCurve,
    Linearity,
    NoiseLevel,
    PairedMeasure,
    PodSpectrum,
    SidedMeasure,
    ValueRanges,
)

__all__ = [
    "AnalysisSummary",
    "DataAnalysis",
    "Calculator",
    "GaussianKernel",
    "Kernel",
    "KernelRidge",
    "LinearKernel",
    "Measure",
    "SampledFunction",
    "SampledValues",
    "Side",
    "AxisSpectrum",
    "CorrelationLength",
    "Correlogram",
    "FourierSpectrum",
    "GridSpectra",
    "IntrinsicDimension",
    "LearningCurve",
    "Linearity",
    "NoiseLevel",
    "PairedMeasure",
    "PodSpectrum",
    "SidedMeasure",
    "ValueRanges",
]
