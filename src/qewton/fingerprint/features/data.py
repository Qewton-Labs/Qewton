"""DataLayoutFeatures: how much data there is and how it is laid out, read from its
shapes and sizes only (see `qewton.equations.analysis.layouts`)."""

from __future__ import annotations

from collections.abc import Callable, Iterator

from qewton.equations.analysis.layouts import SampleLayouts
from qewton.equations.model.layout import SampleLayout
from qewton.fingerprint.features.extractor import FeatureExtractor
from qewton.fingerprint.features.feature import Feature
from qewton.fingerprint.features.source import FingerprintSource, Needs


class DataLayoutFeatures(FeatureExtractor):
    """Sample count, size, storage and the layout of inputs and outputs.

    `inputs.discretizations` and `outputs.discretizations` hold the discretizations
    of the sampled functions ("one value per sample", "grid", "points"). The
    `points.*` features are about the sampled fields only, and absent if there are
    none. `bytes` is absent if a backend cannot measure its data.
    """

    group = "data"
    needs = (Needs.SAMPLES,)
    produces = (
        "samples",
        "bytes",
        "in_memory",
        "shapes_complete",
        "inputs.discretizations",
        "inputs.field",
        "outputs.discretizations",
        "outputs.field",
        "points.fixed",
        "points.placed",
        "points.min",
        "points.max",
    )

    def extract(self, source: FingerprintSource) -> Iterator[Feature]:
        mapping = source.task.mapping
        layouts = source.ctx.sample_layouts
        every = list(layouts)
        yield self.feature(
            "samples",
            source.task.sample_count,
            _named(every, lambda l: str(len(l.samples))),
        )
        yield from self._storage(layouts)
        inputs, outputs = layouts.sides(mapping)
        yield from self._side("inputs", inputs)
        yield from self._side("outputs", outputs)
        fields = [layout for layout in every if layout.field]
        if fields:
            yield from self._points(fields)

    def _storage(self, layouts: SampleLayouts) -> Iterator[Feature]:
        """Size, storage and whether every sample's shape is known."""
        if layouts.nbytes is not None:
            exact = all(layout.samples.nbytes_exact for layout in layouts)
            yield self.feature(
                "bytes",
                layouts.nbytes,
                "exact" if exact else "estimated from probed samples",
            )
        stored = layouts.read_on_access
        yield self.feature(
            "in_memory",
            not stored,
            f"read on access: {_named(list(stored))}" if stored else "all in memory",
        )
        partial = [layout for layout in layouts if not layout.samples.complete]
        yield self.feature(
            "shapes_complete",
            not partial,
            f"shapes probed for {_named(partial)}" if partial else "every shape known",
        )

    def _side(self, side: str, layouts: list[SampleLayout]) -> Iterator[Feature]:
        """The discretizations of the sampled inputs or outputs."""
        yield self.feature(
            f"{side}.discretizations",
            {layout.discretization for layout in layouts},
            _named(layouts, lambda l: l.discretization.value),
        )
        fields = [layout for layout in layouts if layout.field]
        yield self.feature(
            f"{side}.field", bool(fields), _named(fields, SampleLayout.where)
        )

    def _points(self, fields: list[SampleLayout]) -> Iterator[Feature]:
        """Whether the points of the fields stay the same and are known, and how many."""
        changing = [layout for layout in fields if layout.varies]
        yield self.feature(
            "points.fixed",
            not changing,
            _named(changing, SampleLayout.where) or "same layout in every sample",
        )
        unknown = [layout for layout in fields if not layout.positions_known]
        yield self.feature(
            "points.placed",
            not unknown,
            (
                f"positions unknown: {_named(unknown)}"
                if unknown
                else "positions known from a geometry or a grid"
            ),
        )
        counts = [n for layout in fields for n in layout.point_counts]
        yield self.feature(
            "points.min", min(counts), "fewest points in a sample of a field"
        )
        yield self.feature(
            "points.max", max(counts), "most points in a sample of a field"
        )


def _named(
    layouts: list[SampleLayout], describe: Callable[[SampleLayout], str] | None = None
) -> str:
    """The layouts' function names, each followed by `describe(layout)` if given."""
    if describe is None:
        return ", ".join(layout.name for layout in layouts)
    return "; ".join(f"{layout.name}: {describe(layout)}" for layout in layouts)
