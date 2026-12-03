"""TaskFeatures: what is asked of the problem."""

from __future__ import annotations

from collections.abc import Iterator

from qewton.equations.model.task import Role, TaskKind
from qewton.fingerprint.features.extractor import FeatureExtractor
from qewton.fingerprint.features.feature import Feature
from qewton.fingerprint.features.source import FingerprintSource


class TaskFeatures(FeatureExtractor):
    """The kind of task (`Task.kind`), its roles and how each unknown can be
    trained."""

    group = "task"
    produces = (
        "kind",
        "equations",
        "time_dependent",
        "unknowns",
        "varying",
        "varying_sets",
        "observed",
        "training_modes",
    )

    def extract(self, source: FingerprintSource) -> Iterator[Feature]:
        task = source.task
        names = self.listed
        yield self.feature("kind", task.kind, self._why(source))
        equations = bool(task.problem.constraints)
        yield self.feature(
            "equations",
            equations,
            "constraints are given" if equations else "no constraints",
        )
        time = task.problem.time
        yield self.feature(
            "time_dependent",
            time is not None,
            f"time is {time.name}" if time is not None else "no time",
        )
        yield self.feature("unknowns", len(task.unknowns), names(task.unknowns, _name))
        varying = task.with_role(Role.VARYING)
        yield self.feature("varying", len(varying), names(varying, _name))
        yield self.feature(
            "varying_sets", len(task.varying_sets), names(task.varying_sets)
        )
        yield self.feature("observed", len(task.observed), names(task.observed, _name))
        modes = source.ctx.training_modes
        yield self.feature(
            "training_modes",
            set(modes.values()),
            "; ".join(f"{u.name}: {m.value}" for u, m in modes.items()),
        )

    @staticmethod
    def _why(source: FingerprintSource) -> str:
        task = source.task
        kind = task.kind
        if kind is TaskKind.LEARNED_MAPPING:
            return f"learns {task.mapping}"
        if kind is TaskKind.INVERSE:
            return f"samples of {FeatureExtractor.listed(task.observed, _name)}"
        if kind is TaskKind.PARAMETER_SWEEP:
            return f"{len(task.batch_axes)} batch axes"
        return "no samples and nothing varies"


def _name(function) -> str:
    return function.name
