"""DataLayoutFeatures: how much data there is and how it is laid out, read from its
shapes and sizes only (see `qewton.equations.analysis.layouts`)."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence

from qewton.equations.analysis.layouts import SampleLayouts, SampleSides
from qewton.equations.model.axes import GridSpacing
from qewton.equations.model.layout import SampleLayout
from qewton.fingerprint.features.extractor import FeatureExtractor
from qewton.fingerprint.features.feature import Feature
from qewton.fingerprint.features.names import DataFeature
from qewton.fingerprint.features.source import FingerprintSource, Needs


class DataLayoutFeatures(FeatureExtractor):
    """Sample count, size, storage and the layout of inputs and outputs.

    The inputs are the varying functions and the outputs the unknowns (see
    `SampleLayouts.sides`). `inputs.discretizations` and `outputs.discretizations`
    hold the discretizations of the sampled functions ("one value per sample",
    "grid", "points"). The `points.*` features are about the sampled fields only,
    and absent if there are none, and `grids.spacing` about the fields on grids.
    `bytes` is absent if a backend cannot measure its data.
    """

    needs = (Needs.SAMPLES,)
    produces = tuple(DataFeature)

    def extract(self, source: FingerprintSource) -> Iterator[Feature]:
        layouts = source.ctx.sample_layouts
        every = list(layouts)
        sides = layouts.sides(source.task)
        yield self._samples(every, sides)
        yield from self._storage(layouts)
        yield from self._side(
            DataFeature.INPUTS_DISCRETIZATIONS, DataFeature.INPUTS_FIELD, sides.inputs
        )
        yield from self._side(
            DataFeature.OUTPUTS_DISCRETIZATIONS,
            DataFeature.OUTPUTS_FIELD,
            sides.outputs,
        )
        fields = [layout for layout in every if layout.field]
        if fields:
            yield from self._points(fields)
            yield from self._spacing(fields)

    def _samples(self, every: Sequence[SampleLayout], sides: SampleSides) -> Feature:
        """The number of samples: the instances inputs and outputs pair up over, else
        the fewest of any sampled function."""
        each = _named(every, lambda l: str(l.count))
        instances = sides.instances
        if instances is None:
            return self.feature(
                DataFeature.SAMPLES, min(layout.count for layout in every), each
            )
        return self.feature(
            DataFeature.SAMPLES,
            len(instances),
            f"{each}; {len(instances)} paired instances",
        )

    def _storage(self, layouts: SampleLayouts) -> Iterator[Feature]:
        """Size, storage and whether every sample's shape is known."""
        if layouts.nbytes is not None:
            exact = all(layout.samples.nbytes_exact for layout in layouts)
            yield self.feature(
                DataFeature.BYTES,
                layouts.nbytes,
                "exact" if exact else "estimated from probed samples",
            )
        stored = layouts.read_on_access
        yield self.feature(
            DataFeature.IN_MEMORY,
            not stored,
            f"read on access: {_named(list(stored))}" if stored else "all in memory",
        )
        partial = [layout for layout in layouts if not layout.samples.complete]
        yield self.feature(
            DataFeature.SHAPES_COMPLETE,
            not partial,
            f"shapes probed for {_named(partial)}" if partial else "every shape known",
        )

    def _side(
        self,
        discretizations: DataFeature,
        field: DataFeature,
        layouts: Sequence[SampleLayout],
    ) -> Iterator[Feature]:
        """The discretizations of the sampled inputs or outputs."""
        yield self.feature(
            discretizations,
            {layout.discretization for layout in layouts},
            _named(layouts, lambda l: l.discretization.value),
        )
        fields = [layout for layout in layouts if layout.field]
        yield self.feature(field, bool(fields), _named(fields, SampleLayout.where))

    def _points(self, fields: Sequence[SampleLayout]) -> Iterator[Feature]:
        """Whether the points of the fields stay the same and are known, and how many."""
        changing = [layout for layout in fields if layout.varies]
        yield self.feature(
            DataFeature.POINTS_FIXED,
            not changing,
            _named(changing, SampleLayout.where) or "same layout in every sample",
        )
        unknown = [layout for layout in fields if not layout.positions_known]
        yield self.feature(
            DataFeature.POINTS_PLACED,
            not unknown,
            (
                f"positions unknown: {_named(unknown)}"
                if unknown
                else "positions known from a geometry or a grid"
            ),
        )
        counts = [n for layout in fields for n in layout.point_counts]
        yield self.feature(
            DataFeature.POINTS_MIN, min(counts), "fewest points in a sample of a field"
        )
        yield self.feature(
            DataFeature.POINTS_MAX, max(counts), "most points in a sample of a field"
        )

    def _spacing(self, fields: Sequence[SampleLayout]) -> Iterator[Feature]:
        """How the grids of the fields are spaced, the worst of them."""
        found = {}
        for layout in fields:
            spacing = GridSpacing.worst(
                axes.spacing  # type: ignore[misc]
                for axes in layout.coordinate_axes() or ()
                if axes.spacing is not None
            )
            if spacing is not None:
                found[layout] = spacing
        worst = GridSpacing.worst(found.values())
        if worst is not None:
            yield self.feature(
                DataFeature.GRIDS_SPACING,
                worst,
                _named(list(found), lambda l: found[l].value),
            )


def _named(
    layouts: Sequence[SampleLayout], describe: Callable[[SampleLayout], str] | None = None
) -> str:
    """The layouts' function names, each followed by `describe(layout)` if given."""
    if describe is None:
        return ", ".join(layout.name for layout in layouts)
    return "; ".join(f"{layout.name}: {describe(layout)}" for layout in layouts)
