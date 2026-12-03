"""Fingerprints of tasks: named, typed features read from a task's analysis, stored as
JSON. Recommendations built on them are planned; see README.md.

    from qewton.fingerprint import Fingerprint

    fingerprint = Fingerprint.of(task)
    print(fingerprint)
"""

from qewton.fingerprint.features import (
    DataLayoutFeatures,
    DomainKind,
    EquationFeatures,
    Feature,
    FeatureError,
    FeatureExtractor,
    FeatureKind,
    Fingerprint,
    FingerprintSource,
    GeometryFeatures,
    Needs,
    TaskFeatures,
)

__all__ = [
    "DataLayoutFeatures",
    "DomainKind",
    "EquationFeatures",
    "Feature",
    "FeatureError",
    "FeatureExtractor",
    "FeatureKind",
    "Fingerprint",
    "FingerprintSource",
    "GeometryFeatures",
    "Needs",
    "TaskFeatures",
]
