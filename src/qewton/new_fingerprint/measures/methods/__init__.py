"""The built-in measures on the drawn samples of a task, one module each; importing
this package registers them in this order.

- `ranges.py`: `ValueRanges`, finite values, constant functions, scales of the
  components;
- `pod.py`: `PodSpectrum`, principal components of the fields across the samples;
- `fourier.py`: `FourierSpectrum`, energy per wavenumber of the fields on grids, its
  decay, periodicity;
- `noise.py`: `NoiseLevel`, noise of the fields on grids, from differences of
  neighbours;
- `correlation.py`: `CorrelationLength`, the distance over which the values of a
  field go together;
- `manifold.py`: `IntrinsicDimension`, the dimension of the set the samples lie on;
- `mapping.py`: `Linearity` and `LearningCurve`, how well a linear and a nonlinear
  map from the inputs explain the outputs, scored by kernel ridge regression
  (`regression.py`).

Each module holds the `FeatureName` enum of the features of its measure.
"""

from qewton.new_fingerprint.measures.methods.ranges import ValueFeature, ValueRanges
from qewton.new_fingerprint.measures.methods.pod import PodFeature, PodShares, PodSpectrum
from qewton.new_fingerprint.measures.methods.fourier import (
    AxisSpectrum,
    FourierFeature,
    FourierSpectrum,
    GridSpectra,
    Regularity,
)
from qewton.new_fingerprint.measures.methods.noise import NoiseFeature, NoiseLevel
from qewton.new_fingerprint.measures.methods.correlation import (
    CorrelationFeature,
    CorrelationLength,
    Correlogram,
)
from qewton.new_fingerprint.measures.methods.manifold import (
    IntrinsicDimension,
    ManifoldFeature,
)
from qewton.new_fingerprint.measures.methods.regression import (
    GaussianKernel,
    Kernel,
    KernelRidge,
    LinearKernel,
)
from qewton.new_fingerprint.measures.methods.mapping import (
    LearningCurve,
    Linearity,
    MappingFeature,
    PairedMeasure,
)

__all__ = [
    "AxisSpectrum",
    "CorrelationFeature",
    "CorrelationLength",
    "Correlogram",
    "FourierFeature",
    "FourierSpectrum",
    "GaussianKernel",
    "GridSpectra",
    "IntrinsicDimension",
    "Kernel",
    "KernelRidge",
    "LearningCurve",
    "Linearity",
    "LinearKernel",
    "ManifoldFeature",
    "MappingFeature",
    "NoiseFeature",
    "NoiseLevel",
    "PairedMeasure",
    "PodFeature",
    "PodShares",
    "PodSpectrum",
    "Regularity",
    "ValueFeature",
    "ValueRanges",
]
