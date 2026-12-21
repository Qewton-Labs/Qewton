"""Feature layer: the features of a task and the classes that read them.

- `feature.py`: `Feature`, one named fact about a task, and `FeatureKind`, the type
  of its value;
- `names.py`: `FeatureName`, the base of the enums of feature names;
- `extractor.py`: `Extractor`, the registered family of classes that read one group
  of features from a task;
- `fingerprint.py`: `Fingerprint`, the features of one task, by name.
"""

from qewton.problems.fingerprint.features.feature import (
    Feature,
    FeatureError,
    FeatureKind,
)
from qewton.problems.fingerprint.features.names import FeatureName
from qewton.problems.fingerprint.features.extractor import Extractor
from qewton.problems.fingerprint.features.fingerprint import Fingerprint

__all__ = [
    "Extractor",
    "Feature",
    "FeatureError",
    "FeatureKind",
    "FeatureName",
    "Fingerprint",
]
