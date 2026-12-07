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

The measures of the inputs and of the outputs, each side apart, are `SidedMeasure`s
(sided.py); those of how the outputs follow from the inputs are `PairedMeasure`s
(mapping.py). Every computation on the samples runs on the backend of the analysis
(see `Calculator`); only results of one value per sample or per wavenumber are read
back.
"""

from qewton.fingerprint.measures.methods.sided import SidedMeasure
from qewton.fingerprint.measures.methods.ranges import ValueRanges
from qewton.fingerprint.measures.methods.pod import PodNames, PodSpectrum
from qewton.fingerprint.measures.methods.fourier import (
    AxisSpectrum,
    FourierNames,
    FourierSpectrum,
    GridSpectra,
)
from qewton.fingerprint.measures.methods.noise import NoiseLevel
from qewton.fingerprint.measures.methods.correlation import (
    CorrelationLength,
    CorrelationNames,
    Correlogram,
)
from qewton.fingerprint.measures.methods.manifold import (
    IntrinsicDimension,
    ManifoldNames,
)
from qewton.fingerprint.measures.methods.mapping import (
    LearningCurve,
    Linearity,
    PairedMeasure,
)

__all__ = [
    "SidedMeasure",
    "ValueRanges",
    "PodNames",
    "PodSpectrum",
    "AxisSpectrum",
    "FourierNames",
    "FourierSpectrum",
    "GridSpectra",
    "NoiseLevel",
    "CorrelationLength",
    "CorrelationNames",
    "Correlogram",
    "IntrinsicDimension",
    "ManifoldNames",
    "LearningCurve",
    "Linearity",
    "PairedMeasure",
]
