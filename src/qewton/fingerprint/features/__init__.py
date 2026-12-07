"""Features and fingerprints.

A `Fingerprint` is the record of named `Feature`s of one task. Each group of
features comes from a `FeatureExtractor` subclass; defining one registers it. The
extractors of this package cover the task, its equations, its geometry and the
layout of its data; the measures of the values of the data are in
`qewton.fingerprint.measures`, and their feature names here.
"""

from qewton.fingerprint.features.extractor import FeatureExtractor
from qewton.fingerprint.features.feature import Feature, FeatureError, FeatureKind
from qewton.fingerprint.features.fingerprint import Fingerprint
from qewton.fingerprint.features.names import (
    AnalysisFeature,
    CorrelationFeature,
    DataFeature,
    EquationFeature,
    FeatureName,
    FourierFeature,
    GeometryFeature,
    ManifoldFeature,
    MappingFeature,
    NoiseFeature,
    PodFeature,
    TaskFeature,
    ValueFeature,
)
from qewton.fingerprint.features.source import FingerprintSource, Needs

# The built-in extractors, registered in this order.
from qewton.fingerprint.features.task import TaskFeatures
from qewton.fingerprint.features.equations import EquationFeatures
from qewton.fingerprint.features.domains import DomainKind, Regularity
from qewton.fingerprint.features.geometry import GeometryFeatures
from qewton.fingerprint.features.data import DataLayoutFeatures

__all__ = [
    "Feature",
    "FeatureError",
    "FeatureKind",
    "FeatureExtractor",
    "Fingerprint",
    "FeatureName",
    "TaskFeature",
    "EquationFeature",
    "GeometryFeature",
    "DataFeature",
    "ValueFeature",
    "PodFeature",
    "FourierFeature",
    "CorrelationFeature",
    "ManifoldFeature",
    "NoiseFeature",
    "MappingFeature",
    "AnalysisFeature",
    "FingerprintSource",
    "Needs",
    "TaskFeatures",
    "EquationFeatures",
    "DomainKind",
    "Regularity",
    "GeometryFeatures",
    "DataLayoutFeatures",
]
