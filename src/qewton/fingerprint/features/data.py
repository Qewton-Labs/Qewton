"""DataLayoutFeatures: how much data there is and how it is laid out, read from its
shapes and sizes only (see `qewton.equations.analysis.layouts`)."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

from qewton.equations import GridSpacing, SampleLayout, SampleLayouts, SampleSides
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
        each = self.each({layout: layout.count for layout in every})
        if sides.instances is None:
            return self.feature(DataFeature.SAMPLES, sides.count, each)
        return self.feature(
            DataFeature.SAMPLES, sides.count, f"{each}; {sides.count} paired instances"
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
            f"read on access: {self.named(stored)}" if stored else "all in memory",
        )
        partial = [layout for layout in layouts if not layout.samples.complete]
        yield self.feature(
            DataFeature.SHAPES_COMPLETE,
            not partial,
            (
                f"shapes probed for {self.named(partial)}"
                if partial
                else "every shape known"
            ),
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
            self.each({layout: layout.discretization.value for layout in layouts}),
        )
        fields = [layout for layout in layouts if layout.field]
        yield self.feature(
            field, bool(fields), self.each({layout: layout.where() for layout in fields})
        )

    def _points(self, fields: Sequence[SampleLayout]) -> Iterator[Feature]:
        """Whether the points of the fields stay the same and are known, and how many."""
        changing = [layout for layout in fields if layout.varies]
        yield self.feature(
            DataFeature.POINTS_FIXED,
            not changing,
            self.each({layout: layout.where() for layout in changing})
            or "same layout in every sample",
        )
        unknown = [layout for layout in fields if not layout.positions_known]
        yield self.feature(
            DataFeature.POINTS_PLACED,
            not unknown,
            (
                f"positions unknown: {self.named(unknown)}"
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
        found = {
            layout: layout.spacing for layout in fields if layout.spacing is not None
        }
        worst = GridSpacing.worst(found.values())
        if worst is not None:
            yield self.feature(
                DataFeature.GRIDS_SPACING,
                worst,
                self.each({layout: spacing.value for layout, spacing in found.items()}),
            )
