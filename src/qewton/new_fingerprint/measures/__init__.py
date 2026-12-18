"""Measure layer: features from the values of the array data, on request.

- `measurement.py`: `Measurement`, which measures run on how many samples, and
  `MeasurementFeature`, how it ran;
- `values.py`: `SampledValues`, the drawn samples as tensors of one backend, one
  `SampledFunction` per array data, and their `Pairing`;
- `measure.py`: `Measure`, the registered family of measures, and `SidedMeasure`,
  a measure of the inputs and outputs apart;
- `requirement.py`: `Requirement`, what a measure needs of a function
  (`SampleNeed`), and `Skipped`, what it did not read;
- `compute.py`: `Calculator`, the computations on a backend, and `Spectrum`;
- `methods/`: the built-in measures.
"""

# The methods list their public names in their own __all__.
# pylint: disable=wildcard-import,unused-wildcard-import
from qewton.new_fingerprint.measures.compute import Calculator, Spectrum
from qewton.new_fingerprint.measures.requirement import Requirement, SampleNeed, Skipped
from qewton.new_fingerprint.measures.values import Pairing, SampledFunction, SampledValues
from qewton.new_fingerprint.measures.measure import Measure, SidedMeasure
from qewton.new_fingerprint.measures.measurement import Measurement, MeasurementFeature
from qewton.new_fingerprint.measures import methods
from qewton.new_fingerprint.measures.methods import *

__all__ = [
    "Calculator",
    "Measure",
    "Measurement",
    "MeasurementFeature",
    "Pairing",
    "Requirement",
    "SampledFunction",
    "SampledValues",
    "SampleNeed",
    "SidedMeasure",
    "Skipped",
    "Spectrum",
    *methods.__all__,
]
