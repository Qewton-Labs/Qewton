from qewton.data.dataloaders.sampler.point_sampler import PointSampler
from qewton.graphs.node_properties import NodeProperty


class RandomUniformSampler(PointSampler):
    """Samples points uniformly at random from a geometry."""

    properties = PointSampler.properties | {NodeProperty.RANDOM}

    @property
    def runs_in_step(self) -> bool:
        """Whether the points are drawn inside a compiled training step,
        from the key of the run: unless a filter (which draws until enough
        points pass), a cache, mesh or discretization mode, or portable
        keys (NumPy, on the host) need the host."""
        return (
            self.filter_fn is None
            and not self.created_cache
            and not self.mesh_mode
            and self._active_discretization is None
            and self.backend.random.portable is None
        )

    def step_inputs(self) -> tuple[tuple, tuple]:
        """Nothing: the draws come from the key of the run."""
        return (), ()

    def forward_in_step(self, fixed: tuple, varying: tuple):
        return self.forward()

    def sample_points(self):
        return self._sample(self.batch_size)

    def _batch_of_part(self):
        """Drawn on the fly, only the rank's part of the points (from the
        key of the rank); else as the base class."""
        if self.created_cache or self.mesh_mode or self._active_discretization is not None:
            return super()._batch_of_part()
        part = self._part_of(self.batch_size)
        points, normals = self._sample(part.stop - part.start)
        self.sampled_geometry.set_current_discretization(points, None)
        return (points, normals) if self.compute_normals else points

    def _sample(self, n_points: int):
        """`n_points` points (and normals) drawn uniformly, filtered."""
        if self.filter_fn is None:
            return self._internal_sampling(n_points)
        # with filtering
        points = self.backend.math.empty((0, self.geometry.dim), device=self._device)
        normals = self.backend.math.empty((0, self.geometry.dim), device=self._device)
        current_n = n_points
        total_sampled_points = 0
        while len(points) < n_points:
            total_sampled_points += current_n
            new_points, new_normals = self._internal_sampling(current_n)
            filter_fulfilled = self._evaluate_filter(new_points)
            points = self.backend.math.concatenate(
                (points, new_points[filter_fulfilled]), axis=0
            )
            if self.compute_normals:
                normals = self.backend.math.concatenate(
                    (normals, new_normals[filter_fulfilled]), axis=0
                )
            # Sample enough for the missing points at the acceptance rate so
            # far, ten times more while no point was accepted yet.
            missing = n_points - len(points)
            if len(points) == 0:
                current_n = 10 * current_n
            else:
                current_n = int(1.1 * missing * total_sampled_points / len(points))
            current_n = int(max(min(1.0e6, current_n), 100))
        if self.compute_normals:
            return points[:n_points], normals[:n_points]
        return points[:n_points], None

    def _internal_sampling(self, n_points):
        """Samples random uniform points from the geometry."""
        if self.has_boundary_geometry:
            sample_out = self.geometry.sample_random_uniform(
                n_points,
                device=self._device,
                include_normals=self.compute_normals,  # type: ignore
            )
            if self.compute_normals:
                return sample_out[0], sample_out[1]
            return sample_out, None
        return (
            self.geometry.sample_random_uniform(n_points, device=self._device),
            None,
        )
