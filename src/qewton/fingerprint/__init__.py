"""Fingerprints of tasks and the approaches recommended for them.

    from qewton.fingerprint import Fingerprint, recommend

    fingerprint = Fingerprint.of(task)    # named, typed features, stored as JSON
    print(recommend(task))                # every approach, ranked, with its reasons

    # Measure the values of the data too, on 100 samples by default:
    print(recommend(task, analysis=DataAnalysis(samples=200)))

See README.md for how to add features and approaches.
"""

from qewton.fingerprint import approaches, measures
from qewton.fingerprint.approaches import *  # noqa: F401,F403  # pylint: disable=wildcard-import,unused-wildcard-import
from qewton.fingerprint.measures import *  # noqa: F401,F403  # pylint: disable=wildcard-import,unused-wildcard-import
from qewton.fingerprint.features import (
    AnalysisFeature,
    CorrelationFeature,
    DataFeature,
    DataLayoutFeatures,
    DomainKind,
    EquationFeature,
    EquationFeatures,
    Feature,
    FeatureError,
    FeatureExtractor,
    FeatureKind,
    FeatureName,
    Fingerprint,
    FingerprintSource,
    FourierFeature,
    GeometryFeature,
    ManifoldFeature,
    GeometryFeatures,
    MappingFeature,
    Needs,
    NoiseFeature,
    PodFeature,
    Regularity,
    TaskFeature,
    TaskFeatures,
    ValueFeature,
)

__all__ = (
    list(approaches.__all__)
    + list(measures.__all__)
    + [
        "AnalysisFeature",
        "CorrelationFeature",
        "DataFeature",
        "DataLayoutFeatures",
        "DomainKind",
        "EquationFeature",
        "EquationFeatures",
        "Feature",
        "FeatureError",
        "FeatureExtractor",
        "FeatureKind",
        "FeatureName",
        "Fingerprint",
        "FingerprintSource",
        "FourierFeature",
        "GeometryFeature",
        "ManifoldFeature",
        "GeometryFeatures",
        "MappingFeature",
        "Needs",
        "NoiseFeature",
        "PodFeature",
        "Regularity",
        "TaskFeature",
        "TaskFeatures",
        "ValueFeature",
    ]
)
