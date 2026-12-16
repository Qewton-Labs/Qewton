"""TaskFeatures: what is asked of the problem."""

from __future__ import annotations

from collections.abc import Iterator

from qewton.equations import Role
from qewton.fingerprint.features.extractor import FeatureExtractor
from qewton.fingerprint.features.feature import Feature
from qewton.fingerprint.features.names import TaskFeature
from qewton.fingerprint.features.source import FingerprintSource


class TaskFeatures(FeatureExtractor):
    """The kind of task (`Task.kind`), its roles and how each unknown can be
    trained."""

    produces = tuple(TaskFeature)

    def extract(self, source: FingerprintSource) -> Iterator[Feature]:
        task = source.task
        yield self.feature(TaskFeature.KIND, task.kind, task.kind_reason)
        equations = bool(task.problem.constraints)
        yield self.feature(
            TaskFeature.EQUATIONS,
            equations,
            "constraints are given" if equations else "no constraints",
        )
        time = task.problem.time
        yield self.feature(
            TaskFeature.TIME_DEPENDENT,
            time is not None,
            f"time is {time.name}" if time is not None else "no time",
        )
        yield self.feature(
            TaskFeature.UNKNOWNS, len(task.unknowns), self.named(task.unknowns)
        )
        varying = task.with_role(Role.VARYING)
        yield self.feature(TaskFeature.VARYING, len(varying), self.named(varying))
        yield self.feature(
            TaskFeature.VARYING_SETS,
            len(task.varying_sets),
            self.listed(task.varying_sets),
        )
        yield self.feature(
            TaskFeature.OBSERVED,
            len(task.observed),
            self.listed(f.name for f in task.observed),
        )
        noisy = [f for f, data in task.data.items() if data.noisy]
        yield self.feature(
            TaskFeature.NOISY,
            bool(noisy),
            (
                f"noisy data of {self.listed(f.name for f in noisy)}"
                if noisy
                else "no noisy data"
            ),
        )
        modes = source.ctx.training_modes
        yield self.feature(
            TaskFeature.TRAINING_MODES,
            set(modes.values()),
            "; ".join(f"{u.name}: {m.value}" for u, m in modes.items()),
        )
