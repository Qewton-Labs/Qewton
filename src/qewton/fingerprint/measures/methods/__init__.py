"""The built-in measures on the drawn samples of a task, one module each;
importing this package registers them in this order.

ValueRanges         ranges.py       finite values, constant functions, scales of
                                    the components
PodSpectrum         pod.py          principal components of the fields across the
                                    samples
FourierSpectrum     fourier.py      energy per wavenumber of the fields on grids,
                                    its decay, periodicity
NoiseLevel          noise.py        noise of the fields on grids, from differences
                                    of neighbours
CorrelationLength   correlation.py  the distance over which the values of a field
                                    go together
IntrinsicDimension  manifold.py     the dimension of the set the samples lie on
Linearity           mapping.py      how well a linear map from the inputs explains
                                    the outputs
LearningCurve       mapping.py      how well a nonlinear fit does, and whether more
                                    samples help

Each module also holds the `FeatureName` enum of the features its measure produces
(`PodFeature`, `FourierFeature`, ...), whose descriptions read the measure's
constants.

The measures of the inputs and of the outputs, each side apart, are `SidedMeasure`s
(sided.py); those of how the outputs follow from the inputs are `PairedMeasure`s
(mapping.py), scored by kernel ridge regression (`KernelRidge`, regression.py).
Every computation on the samples runs on the backend of the analysis (see
`Calculator`); only results of one value per sample or per wavenumber are read back.
"""

from qewton.fingerprint.measures.methods.sided import SidedMeasure
from qewton.fingerprint.measures.methods.ranges import ValueFeature, ValueRanges
from qewton.fingerprint.measures.methods.pod import (
    PodFeature,
    PodNames,
    PodShares,
    PodSpectrum,
)
from qewton.fingerprint.measures.methods.fourier import (
    AxisSpectrum,
    FourierFeature,
    FourierNames,
    FourierSpectrum,
    GridSpectra,
    Regularity,
)
from qewton.fingerprint.measures.methods.noise import NoiseFeature, NoiseLevel
from qewton.fingerprint.measures.methods.correlation import (
    CorrelationFeature,
    CorrelationLength,
    CorrelationNames,
    Correlogram,
)
from qewton.fingerprint.measures.methods.manifold import (
    IntrinsicDimension,
    ManifoldFeature,
    ManifoldNames,
)
from qewton.fingerprint.measures.methods.regression import (
    GaussianKernel,
    Kernel,
    KernelRidge,
    LinearKernel,
)
from qewton.fingerprint.measures.methods.mapping import (
    LearningCurve,
    Linearity,
    MappingFeature,
    PairedMeasure,
)

__all__ = [
    "SidedMeasure",
    "ValueFeature",
    "ValueRanges",
    "PodFeature",
    "PodNames",
    "PodShares",
    "PodSpectrum",
    "AxisSpectrum",
    "FourierFeature",
    "FourierNames",
    "FourierSpectrum",
    "GridSpectra",
    "Regularity",
    "NoiseFeature",
    "NoiseLevel",
    "CorrelationFeature",
    "CorrelationLength",
    "CorrelationNames",
    "Correlogram",
    "IntrinsicDimension",
    "ManifoldFeature",
    "ManifoldNames",
    "GaussianKernel",
    "Kernel",
    "KernelRidge",
    "LinearKernel",
    "LearningCurve",
    "Linearity",
    "MappingFeature",
    "PairedMeasure",
]
