"""Features and fingerprints.

A `Fingerprint` is the record of named `Feature`s of one task. Each group of
features comes from a `FeatureExtractor` subclass; defining one registers it. The
extractors of this package cover the task, its equations, its geometry and the
layout of its data; the measures of the values of the data, and the names of their
features, are in `qewton.fingerprint.measures`.
"""

from qewton.fingerprint.features.extractor import FeatureExtractor, Named
from qewton.fingerprint.features.feature import Feature, FeatureError, FeatureKind
from qewton.fingerprint.features.fingerprint import Fingerprint
from qewton.fingerprint.features.names import (
    DataFeature,
    EquationFeature,
    FeatureName,
    GeometryFeature,
    TaskFeature,
)
from qewton.fingerprint.features.source import FingerprintSource, Needs

# The built-in extractors, registered in this order.
from qewton.fingerprint.features.task import TaskFeatures
from qewton.fingerprint.features.equations import EquationFeatures
from qewton.fingerprint.features.domains import DomainKind
from qewton.fingerprint.features.geometry import GeometryFeatures
from qewton.fingerprint.features.data import DataLayoutFeatures

__all__ = [
    "Feature",
    "FeatureError",
    "FeatureKind",
    "FeatureExtractor",
    "Named",
    "Fingerprint",
    "FeatureName",
    "TaskFeature",
    "EquationFeature",
    "GeometryFeature",
    "DataFeature",
    "FingerprintSource",
    "Needs",
    "TaskFeatures",
    "EquationFeatures",
    "DomainKind",
    "GeometryFeatures",
    "DataLayoutFeatures",
]
