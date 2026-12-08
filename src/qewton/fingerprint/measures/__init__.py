"""Measures on the values of samples, run by a data analysis on request.

`DataAnalysis` says how many samples to draw and which measures to run; pass it to
`Fingerprint.of(task, analysis=...)` or `recommend(task, analysis=...)`. A measure is
a `Measure` subclass; defining one registers it. What it needs of a function it
reads is a `Requirement` of `SampleNeed`s; what it does not read is `Skipped`. The
built-in measures are in `methods/`, one module each, with the names of the features
they produce (`PodFeature`, ...); `AnalysisFeature` names how an analysis ran.
"""

from qewton.fingerprint.measures.analysis import (
    AnalysisFeature,
    AnalysisSummary,
    DataAnalysis,
)
from qewton.fingerprint.measures.compute import Calculator, Spectrum
from qewton.fingerprint.measures.measure import Measure
from qewton.fingerprint.measures.requirement import Requirement, SampleNeed, Skipped
from qewton.fingerprint.measures.values import (
    Pairing,
    SampledFunction,
    SampledValues,
    Side,
)

# The built-in measures, registered in this order.
from qewton.fingerprint.measures.methods import (
    AxisSpectrum,
    CorrelationFeature,
    CorrelationLength,
    CorrelationNames,
    Correlogram,
    FourierFeature,
    FourierNames,
    FourierSpectrum,
    GaussianKernel,
    GridSpectra,
    IntrinsicDimension,
    Kernel,
    KernelRidge,
    LearningCurve,
    Linearity,
    LinearKernel,
    ManifoldFeature,
    ManifoldNames,
    MappingFeature,
    NoiseFeature,
    NoiseLevel,
    PairedMeasure,
    PodFeature,
    PodNames,
    PodShares,
    PodSpectrum,
    Regularity,
    SidedMeasure,
    ValueFeature,
    ValueRanges,
)

__all__ = [
    "AnalysisFeature",
    "AnalysisSummary",
    "DataAnalysis",
    "Calculator",
    "Spectrum",
    "Measure",
    "Requirement",
    "SampleNeed",
    "Skipped",
    "Pairing",
    "SampledFunction",
    "SampledValues",
    "Side",
    "AxisSpectrum",
    "CorrelationLength",
    "CorrelationNames",
    "Correlogram",
    "FourierNames",
    "FourierSpectrum",
    "GaussianKernel",
    "GridSpectra",
    "IntrinsicDimension",
    "Kernel",
    "KernelRidge",
    "LearningCurve",
    "Linearity",
    "LinearKernel",
    "ManifoldNames",
    "NoiseLevel",
    "PairedMeasure",
    "PodNames",
    "PodShares",
    "PodSpectrum",
    "SidedMeasure",
    "ValueRanges",
    "ValueFeature",
    "PodFeature",
    "FourierFeature",
    "Regularity",
    "NoiseFeature",
    "CorrelationFeature",
    "ManifoldFeature",
    "MappingFeature",
]
